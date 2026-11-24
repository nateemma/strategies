"""058 m1c (research/flh/matrices/m1c.json): two self-sizing Transformers, for insight into what size is sufficient.

CARVE_FAM -- "Model Carving" (Zheng & Sharma, arXiv:2611.27962v1), fixed-pressure variant (their symbolic-task path):
  a LOOPED pre-LN Transformer (the corrected v2 block: RoPE, FFN x4, last-bar pooling, final LayerNorm), `layers`
  distinct blocks applied `loops` times. Every sublayer APPLICATION u writes through a scalar gate g_u >= 0 with an RMS
  -normalised write (their Eq. 1):  z <- z + g_u * rms(z) / rms(y_u) * y_u,  g_u initialised at 0.1.
  Learned DenseFormer-style connections between block applications (Eq. 2):
      h_k <- h_k + rms(h_k) * sum_j c_kj (N(x_j) - N(h_k)),  N(x) = x / rms(x),  ||c_k||_1 <= 1, row sums start at 0.5
  (rows rescaled to L1 <= 1 and signed sum <= 0.95 after every step); x_0 = the input projection.
  Pressure (Eq. 3/5, fixed-lambda form):  pi_u(t) = lambda * ln(1 + rho_t * phi_u / (1 - phi_u)),  phi_u = sublayer
  u's share of per-token FLOPs, rho_t = the fraction of the carving window left. Gate step (Eq. 8): Adam on the loss
  gradient, minus P'(g) = pi_u / (ln 20 * g) divided by the same Adam denominator, clipped at 0; a gate that reaches 0
  stays 0 (permanent removal). Pressure is zero outside the carving window (their cooldown).
  Departures (disclosed in the matrix note): a fixed carving window in EPOCHS (the harness early-stops and these cells
  peak at epochs 1-7); gates have their own Adam (b1 0.9, b2 0.99 as in the paper, lr GATE_LR) -- the harness lr 1e-4
  could not move a 0.1 gate in the window; removed sublayers stay in the graph with g = 0 (no recompilation: at this size
  it saves nothing); lambda rescaled from their CE units to the harness's focal-x10 loss (matrix note).
  Size "loop4" = carving pressure OFF (lambda 0, same architecture/schedule: the control); "loop4c" = pressure on.

L0_FAM -- learned on/off gates (hard-concrete L0, Louizos et al. 2018) on every attention HEAD and every 32-unit group
  of FFN width, on a deliberately oversized Transformer (d_model 128, 8 heads, 4 layers, FFN x4, otherwise the v2
  block). Penalty (via the trainer's extra_loss hook) = lambda * expected fraction of the gated parameters left open.
  Gate logits have their own Adam (lr L0_LR). Eval uses the deterministic gate. Sizes "l0w" / "l0s" = weak / strong
  lambda. Reported: surviving heads and FFN width per layer (`gate_report`).

Both classes set `min_epochs`: the trainer neither tracks the best epoch nor early-stops before it (pressure settles).
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

GATE_INIT = 0.1
GATE_LR = 1e-3
L0_LR = 1e-2
LN20 = math.log(20.0)
_EPS = 1e-6


def _rms(x):
    return mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + _EPS)


class _Adam:
    """a tiny Adam for one parameter array (the gates keep their own optimiser)"""

    def __init__(self, shape, lr, b1=0.9, b2=0.99, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m, self.v, self.t = mx.zeros(shape), mx.zeros(shape), 0

    def direction(self, g):
        """(m_hat / (sqrt(s_hat) + eps), the denominator) after folding in gradient g"""
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        den = mx.sqrt(self.v / (1 - self.b2 ** self.t)) + self.eps
        return mh / den, den


class _RoPEAttn(nn.Module):
    """RoPE multi-head attention returning per-head outputs gated by `head_gate` (B, T, H, hd) before out_proj"""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(d, d) for _ in range(4))
        self.rope = nn.RoPE(self.hd, traditional=False)

    def __call__(self, x, head_gate=None):
        B, T, _ = x.shape
        sp = lambda a: a.reshape(B, T, self.h, self.hd).transpose(0, 2, 1, 3)
        q, k, v = self.rope(sp(self.q_proj(x))), self.rope(sp(self.k_proj(x))), sp(self.v_proj(x))
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd ** -0.5)          # (B, H, T, hd)
        if head_gate is not None:
            o = o * head_gate.reshape(1, self.h, 1, 1)
        return self.out_proj(o.transpose(0, 2, 1, 3).reshape(B, T, self.h * self.hd))


class _Block(nn.Module):
    def __init__(self, d, heads, ffn_mult, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = _RoPEAttn(d, heads)
        self.ff1, self.ff2 = nn.Linear(d, d * ffn_mult), nn.Linear(d * ffn_mult, d)
        self.drop = nn.Dropout(dropout)

    def attn_out(self, z, head_gate=None):
        return self.drop(self.attn(self.ln1(z), head_gate))

    def ffn_out(self, z, unit_gate=None):
        h = nn.gelu(self.ff1(self.ln2(z)))
        if unit_gate is not None:
            h = h * unit_gate
        return self.drop(self.ff2(h))


def _head(final_norm, out, h):
    return mx.softmax(out(final_norm(h)[:, -1, :]), axis=-1)


# ------------------------------------------------------------------ CARVE_FAM
class CarvedLoopTransformer(nn.Module):
    def __init__(self, seq_len, F, C, d=64, heads=4, layers=2, loops=4, ffn_mult=4, dropout=0.1, lam=0.0,
                 carve_start=0.5, carve_end=4.0, min_epochs=4):
        super().__init__()
        self.proj = nn.Linear(F, d)
        self.blocks = [_Block(d, heads, ffn_mult, dropout) for _ in range(layers)]
        self.final_norm, self.out = nn.LayerNorm(d), nn.Linear(d, C)
        self.K = layers * loops                                 # block applications
        self.gates = mx.full((2 * self.K,), GATE_INIT)          # [attn_0, ffn_0, attn_1, ffn_1, ...]
        rows = np.zeros((self.K, self.K), dtype=np.float32)     # row k: inputs x_0..x_k for application k's output
        for k in range(self.K):
            rows[k, :k + 1] = 0.5 / (k + 1)
        self.conn = mx.array(rows)
        self._mask = mx.array(np.tril(np.ones((self.K, self.K), dtype=np.float32)))
        attn_f, ffn_f = 4 * d * d + 2 * seq_len * d, 2 * ffn_mult * d * d        # multiply-adds per token
        total = self.K * (attn_f + ffn_f) + F * d + d * C
        self._phi = mx.array([attn_f / total, ffn_f / total] * self.K)
        self._lam, self._c0, self._c1 = float(lam), float(carve_start), float(carve_end)
        self.min_epochs = int(min_epochs)
        self._dead = mx.zeros((2 * self.K,), dtype=mx.bool_)
        self._opt = _Adam((2 * self.K,), GATE_LR)
        self._gg = None                                         # "_" keys are not parameters (MLX filter)

    def __call__(self, x):
        h = self.proj(x)
        xs = [h]
        for k in range(self.K):
            b = self.blocks[k % len(self.blocks)]
            for s, fn in ((0, b.attn_out), (1, b.ffn_out)):
                y = fn(h)
                h = h + self.gates[2 * k + s] * _rms(h) / _rms(y) * y
            c = (self.conn * self._mask)[k, :k + 1]
            nh = h / _rms(h)
            mix = sum(c[j] * (xs[j] / _rms(xs[j]) - nh) for j in range(k + 1))
            h = h + _rms(h) * mix
            xs.append(h)
        return _head(self.final_norm, self.out, h)

    def pressure(self, progress):
        if self._lam <= 0 or not (self._c0 <= progress < self._c1):
            return mx.zeros_like(self._phi)
        rho = (self._c1 - progress) / (self._c1 - self._c0)
        return self._lam * mx.log(1 + rho * self._phi / (1 - self._phi))

    def pre_update(self, grads):
        """take the gate gradient for the gates' own optimiser; the harness Adam sees zero (gates do not move there)"""
        self._gg = grads["gates"]
        grads["gates"] = mx.zeros_like(grads["gates"])
        return grads

    def post_update(self, progress, lr):
        step, den = self._opt.direction(self._gg)
        pen = self.pressure(progress) / LN20 / mx.maximum(self.gates, 1e-12)          # P'(g) = pi / (ln 20 * g)
        g = mx.maximum(self.gates - GATE_LR * step - GATE_LR * pen / den, 0.0)
        g = mx.where(self._dead, 0.0, g)
        self._dead = self._dead | (g <= 0)
        c = self.conn * self._mask
        l1 = mx.sum(mx.abs(c), axis=1, keepdims=True)
        c = c / mx.maximum(l1, 1.0)
        s = mx.sum(c, axis=1, keepdims=True)
        c = mx.where(s > 0.95, c * 0.95 / mx.maximum(s, 1e-12), c)
        self.gates, self.conn = g, c
        mx.eval(self.gates, self.conn, self._dead, self._opt.m, self._opt.v)


# ------------------------------------------------------------------ L0_FAM
_B, _GAMMA, _ZETA = 2.0 / 3.0, -0.1, 1.1
L0_GROUP = 32


class L0GatedTransformer(nn.Module):
    def __init__(self, seq_len, F, C, d=128, heads=8, layers=4, ffn_mult=4, dropout=0.1, lam=0.0, min_epochs=4,
                 init_logit=3.0):
        super().__init__()
        self.proj = nn.Linear(F, d)
        self.blocks = [_Block(d, heads, ffn_mult, dropout) for _ in range(layers)]
        self.final_norm, self.out = nn.LayerNorm(d), nn.Linear(d, C)
        self.H, self.G, self.L, self.d, self.ffn = heads, (d * ffn_mult) // L0_GROUP, layers, d, d * ffn_mult
        self.head_logit = mx.full((layers, heads), init_logit)
        self.ffn_logit = mx.full((layers, self.G), init_logit)
        head_p, grp_p = 4 * d * (d // heads), 2 * d * L0_GROUP          # params a head / an FFN group carries
        self._w_head, self._w_grp = head_p, grp_p
        self._gated = layers * (heads * head_p + self.G * grp_p)
        self._lam = float(lam)
        self.min_epochs = int(min_epochs)
        self._opt = None
        self._gg = None

    @staticmethod
    def _gate(logit, training):
        if training:
            u = mx.random.uniform(low=1e-6, high=1 - 1e-6, shape=logit.shape)
            s = mx.sigmoid((mx.log(u) - mx.log(1 - u) + logit) / _B)
        else:
            s = mx.sigmoid(logit)
        return mx.clip(s * (_ZETA - _GAMMA) + _GAMMA, 0.0, 1.0)

    def __call__(self, x):
        h = self.proj(x)
        zh, zf = self._gate(self.head_logit, self.training), self._gate(self.ffn_logit, self.training)
        for i, b in enumerate(self.blocks):
            h = h + b.attn_out(h, zh[i])
            h = h + b.ffn_out(h, mx.repeat(zf[i], L0_GROUP))
        return _head(self.final_norm, self.out, h)

    def open_prob(self):
        sh = lambda a: mx.sigmoid(a - _B * math.log(-_GAMMA / _ZETA))
        return sh(self.head_logit), sh(self.ffn_logit)

    def extra_loss(self):
        ph, pf = self.open_prob()
        return self._lam * (self._w_head * mx.sum(ph) + self._w_grp * mx.sum(pf)) / self._gated

    def pre_update(self, grads):
        self._gg = (grads["head_logit"], grads["ffn_logit"])
        grads["head_logit"] = mx.zeros_like(grads["head_logit"])
        grads["ffn_logit"] = mx.zeros_like(grads["ffn_logit"])
        return grads

    def post_update(self, progress, lr):
        if self._opt is None:
            self._opt = (_Adam(self.head_logit.shape, L0_LR), _Adam(self.ffn_logit.shape, L0_LR))
        sh, _ = self._opt[0].direction(self._gg[0])
        sf, _ = self._opt[1].direction(self._gg[1])
        self.head_logit = self.head_logit - L0_LR * sh
        self.ffn_logit = self.ffn_logit - L0_LR * sf
        mx.eval(self.head_logit, self.ffn_logit, *[a for o in self._opt for a in (o.m, o.v)])


# ------------------------------------------------------------------ reports + registration
def gate_report(weights: dict) -> dict:
    """surviving components from a saved weights file's arrays (deterministic gates)"""
    w = {k: np.array(v) for k, v in weights.items()}
    if "gates" in w:
        g = w["gates"]
        return {"kind": "carve", "gates": [round(float(x), 4) for x in g], "alive": int((g > 0).sum()),
                "of": int(len(g)), "alive_attn": int((g[0::2] > 0).sum()), "alive_ffn": int((g[1::2] > 0).sum())}
    if "head_logit" in w:
        z = lambda a: np.clip(1 / (1 + np.exp(-a)) * (_ZETA - _GAMMA) + _GAMMA, 0, 1)
        zh, zf = z(w["head_logit"]), z(w["ffn_logit"])
        return {"kind": "l0", "heads_open_per_layer": [int((r > 0).sum()) for r in zh],
                "ffn_width_open_per_layer": [int((r > 0).sum()) * L0_GROUP for r in zf],
                "heads_of": int(zh.shape[1]), "ffn_width_of": int(zf.shape[1]) * L0_GROUP,
                "partial_gates": int(((zh > 0) & (zh < 1)).sum() + ((zf > 0) & (zf < 1)).sum())}
    return {"kind": "none"}


def register() -> None:
    from NNNClassifierMLX import NNNClassifierMLX_Transformer_Fam

    from research.flh.registry import register_arch

    class CarveFam(NNNClassifierMLX_Transformer_Fam):
        hp: dict = {}

        def create_model(self, seq_len, num_features):
            return CarvedLoopTransformer(seq_len, num_features, self.num_classes, **self.hp)

    class L0Fam(NNNClassifierMLX_Transformer_Fam):
        hp: dict = {}

        def create_model(self, seq_len, num_features):
            return L0GatedTransformer(seq_len, num_features, self.num_classes, **self.hp)

    # lambda values: matrices/m1c.json note (pre-registered, rescaled to the focal x10 loss)
    register_arch("CARVE_FAM", CarveFam, {"loop4": {"hp": {"lam": 0.0}}, "loop4c": {"hp": {"lam": 1.3}}})
    register_arch("L0_FAM", L0Fam, {"l0w": {"hp": {"lam": 0.1}}, "l0s": {"hp": {"lam": 1.0}}})


def report(matrix_path: str) -> dict:
    """gate_report for every CARVE_FAM / L0_FAM cell x fold of a matrix -> <matrix>_gates.json beside it"""
    import json
    from pathlib import Path

    from research.flh.cells import load_matrix, run_dir

    m = load_matrix(matrix_path)
    out = {}
    for c in m.cells:
        if c.arch not in ("CARVE_FAM", "L0_FAM"):
            continue
        h = c.hash()
        out[f"{c.arch}/{c.size}"] = {"hash": h, "folds": {
            w.parent.name: gate_report(mx.load(str(w))) for w in sorted(run_dir(h).rglob("weights.safetensors"))}}
    p = Path(matrix_path).with_name(Path(matrix_path).stem + "_gates.json")
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import sys

    sys.path[:0] = ["NNNC"]
    report(sys.argv[1])
