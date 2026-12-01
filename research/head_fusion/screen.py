"""074 head fusion, steps fit / judge (preregistration.json). Reads capture.py's per-fold feature files.

    fit   --model M --fold F : arms a-f fitted on the fold's fit rows, scored on its test rows
                               -> user_data/data/head_fusion/scores_<M>_<F>.parquet (+ attention weights in the json)
    judge                    : instrument (capture records, liveness) THEN, only if it passes, the AUCs and the rule
                               -> research/head_fusion/result.{json,md}

    cd user_data/strategies && OMP_NUM_THREADS=4 PYTHONPATH=.:evaluation ../../.venv/bin/python research/head_fusion/screen.py fit --model mt2drs --fold f02
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
DATA = STRAT.parents[1] / "user_data" / "data" / "head_fusion"
FOLDS = [f"f{i:02d}" for i in range(2, 15)]
MODELS = ("mt2drs", "mt2d")
ARMS = ("a", "b", "c", "d", "e", "f")
JUDGED = ("b", "c", "d", "e")
D, NH, EPOCHS, PATIENCE, LR, WD = 32, 4, 30, 5, 1e-3, 1e-4


# ---------------------------------------------------------------- attention models (MLX)
def _mlx():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    mx.set_default_device(mx.cpu)
    return mx, nn, optim


def _models():
    mx, nn, _ = _mlx()

    class MHA(nn.Module):
        """multi-head attention (D dims, NH heads), returning the weights too (nn.MultiHeadAttention's computation)."""

        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(D, D) for _ in range(4))

        def __call__(self, q, kv, mask=None):
            B, Lq, Lk, dk = q.shape[0], q.shape[1], kv.shape[1], D // NH
            Q = self.q(q).reshape(B, Lq, NH, dk).transpose(0, 2, 1, 3)
            K = self.k(kv).reshape(B, Lk, NH, dk).transpose(0, 2, 1, 3)
            V = self.v(kv).reshape(B, Lk, NH, dk).transpose(0, 2, 1, 3)
            s = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(dk)
            if mask is not None:                                   # mask (B, Lk): True = present
                s = mx.where(mask[:, None, None, :], s, -1e9)
            w = mx.softmax(s, axis=-1)
            out = (w @ V).transpose(0, 2, 1, 3).reshape(B, Lq, D)
            return self.o(out), w

    class Heads(nn.Module):
        """arm d: tokens = the head summaries; query = the signal head's token."""

        def __init__(self, n_heads: int, nf: int, sig: int):
            super().__init__()
            self.proj, self.emb = nn.Linear(nf, D), mx.zeros((n_heads, D))
            self.att, self.ln, self.out, self.sig = MHA(), nn.LayerNorm(2 * D), nn.Linear(2 * D, 2), sig

        def __call__(self, z):                                     # z (B, n_heads, nf)
            t = self.proj(z) + self.emb
            q = t[:, self.sig: self.sig + 1, :]
            a, w = self.att(q, t)
            return self.out(self.ln(mx.concatenate([a, q], axis=-1)))[:, 0, :], w[:, :, 0, :]

    class Pairs(nn.Module):
        """arm e: tokens = the pairs at one timestamp (concatenated head summaries); no pair embedding."""

        def __init__(self, nin: int):
            super().__init__()
            self.proj, self.att, self.ln, self.out = nn.Linear(nin, D), MHA(), nn.LayerNorm(D), nn.Linear(D, 2)

        def __call__(self, x, mask):                               # x (B, P, nin), mask (B, P)
            t = self.proj(x)
            a, _ = self.att(t, t, mask)
            return self.out(self.ln(t + a))

    return Heads, Pairs


def _train(model, batches_fit, batches_val, loss_fn):
    mx, nn, optim = _mlx()
    opt = optim.AdamW(learning_rate=LR, weight_decay=WD)
    step = nn.value_and_grad(model, loss_fn)
    best, best_w, bad, ep_best = np.inf, None, 0, 0
    for ep in range(EPOCHS):
        model.train()
        for b in batches_fit(ep):
            loss, g = step(model, *b)
            opt.update(model, g)
            mx.eval(model.parameters(), opt.state)
        model.eval()
        v = float(np.mean([float(loss_fn(model, *b)) for b in batches_val()]))
        if v < best - 1e-6:
            best, bad, ep_best = v, 0, ep + 1
            best_w = [(k, mx.array(p)) for k, p in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters())]
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_weights(best_w)
    model.eval()
    return {"best_epoch": ep_best, "val_loss": best}


def _cw(y: np.ndarray) -> np.ndarray:
    n1 = y.mean()
    return np.where(y == 1, 0.5 / n1, 0.5 / (1 - n1)).astype(np.float32)


def arm_d(fit: pd.DataFrame, test: pd.DataFrame, heads: list[str], nf: int) -> tuple[np.ndarray, dict]:
    mx, nn, _ = _mlx()
    Heads, _ = _models()
    zc = [f"z__{h}__{k}" for h in heads for k in range(nf)]
    Z = lambda t: mx.array(t[zc].to_numpy(np.float32).reshape(len(t), len(heads), nf))
    cut = fit["date"].quantile(0.8)
    tr, va = fit[fit["date"] < cut], fit[fit["date"] >= cut]
    ytr, yva = (tr.fwd_ret > 0).to_numpy(int), (va.fwd_ret > 0).to_numpy(int)
    wtr = _cw(ytr)
    wva = np.where(yva == 1, 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean())).astype(np.float32)
    Ztr, Zva = Z(tr), Z(va)
    model = Heads(len(heads), nf, heads.index("signal"))

    def loss_fn(m, z, y, w):
        logits, _ = m(z)
        return (nn.losses.cross_entropy(logits, y, reduction="none") * w).sum() / w.sum()

    rng = np.random.default_rng(1)

    def bf(ep):
        idx = rng.permutation(len(ytr))
        for a in range(0, len(idx), 512):
            i = mx.array(idx[a: a + 512])
            yield Ztr[i], mx.array(ytr)[i], mx.array(wtr)[i]

    def bv():
        for a in range(0, len(yva), 4096):
            yield Zva[a: a + 4096], mx.array(yva[a: a + 4096]), mx.array(wva[a: a + 4096])

    info = _train(model, bf, bv, loss_fn)
    p, w = [], []
    Zte = Z(test)
    for a in range(0, len(test), 8192):
        lg, ww = model(Zte[a: a + 8192])
        p.append(np.asarray(mx.softmax(lg, axis=-1)[:, 1]))
        w.append(np.asarray(ww.mean(axis=1)))                   # (B, n_heads): mean over attention heads
    W = np.concatenate(w)
    info["attention_weight_mean"] = {h: float(W[:, i].mean()) for i, h in enumerate(heads)}
    return np.concatenate(p), info


def _by_date(t: pd.DataFrame, cols: list[str], pairs: list[str]):
    """(T, P, nin) features, (T, P) mask, (T, P) labels, row index (T, P) back into t (-1 = absent)."""
    t = t.reset_index(drop=True)
    dates = np.sort(t["date"].unique())
    di = np.searchsorted(dates, t["date"].to_numpy())
    pi = np.searchsorted(np.array(pairs), t["pair"].to_numpy())
    X = np.zeros((len(dates), len(pairs), len(cols)), np.float32)
    M = np.zeros((len(dates), len(pairs)), bool)
    Y = np.zeros((len(dates), len(pairs)), np.int32)
    R = np.full((len(dates), len(pairs)), -1, np.int64)
    X[di, pi] = t[cols].to_numpy(np.float32)
    M[di, pi] = True
    Y[di, pi] = (t["fwd_ret"].to_numpy(float) > 0).astype(np.int32)
    R[di, pi] = np.arange(len(t))
    return X, M, Y, R


def arm_e(fit: pd.DataFrame, test: pd.DataFrame, heads: list[str], nf: int) -> tuple[np.ndarray, dict]:
    mx, nn, _ = _mlx()
    _, Pairs = _models()
    zc = [f"z__{h}__{k}" for h in heads for k in range(nf)]
    pairs = sorted(set(fit["pair"]) | set(test["pair"]))
    cut = fit["date"].quantile(0.8)
    ytr_all = (fit[fit["date"] < cut].fwd_ret > 0).to_numpy(int)
    w1, w0 = 0.5 / ytr_all.mean(), 0.5 / (1 - ytr_all.mean())
    parts = {}
    for name, t in (("tr", fit[fit["date"] < cut]), ("va", fit[fit["date"] >= cut])):
        X, M, Y, _ = _by_date(t, zc, pairs)
        W = np.where(M, np.where(Y == 1, w1, w0), 0.0).astype(np.float32)
        parts[name] = (mx.array(X), mx.array(M), mx.array(Y), mx.array(W))
    model = Pairs(len(zc))

    def loss_fn(m, x, mask, y, w):
        lg = m(x, mask)
        return (nn.losses.cross_entropy(lg, y, reduction="none") * w).sum() / w.sum()

    rng = np.random.default_rng(1)
    Xtr, Mtr, Ytr, Wtr = parts["tr"]

    def bf(ep):
        idx = rng.permutation(Xtr.shape[0])
        for a in range(0, len(idx), 64):
            i = mx.array(idx[a: a + 64])
            yield Xtr[i], Mtr[i], Ytr[i], Wtr[i]

    def bv():
        Xv, Mv, Yv, Wv = parts["va"]
        for a in range(0, Xv.shape[0], 1024):
            yield Xv[a: a + 1024], Mv[a: a + 1024], Yv[a: a + 1024], Wv[a: a + 1024]

    info = _train(model, bf, bv, loss_fn)
    X, M, _, R = _by_date(test, zc, pairs)
    out = np.full(len(test), np.nan)
    for a in range(0, X.shape[0], 1024):
        lg = model(mx.array(X[a: a + 1024]), mx.array(M[a: a + 1024]))
        p = np.asarray(mx.softmax(lg, axis=-1)[..., 1])
        r = R[a: a + 1024]
        out[r[r >= 0]] = p[r >= 0]
    return out, info


# ---------------------------------------------------------------- fit
def fit(model: str, fid: str) -> dict:
    from research.model_check.core.baselines import _model

    mx, _, _ = _mlx()
    mx.random.seed(1)
    np.random.seed(1)
    cap = json.loads((HERE / "capture" / f"{model}_{fid}.json").read_text())
    if not cap["pass"]:
        raise SystemExit(f"capture {model} {fid} failed its instrument: not fitted")
    heads, nf = cap["heads"], cap["nf"]
    T = pd.read_parquet(DATA / f"{model}_{fid}.parquet")
    fitr = T[T.part == "fit"].sort_values(["date", "pair"]).reset_index(drop=True)
    test = T[T.part == "test"].reset_index(drop=True)
    y = (fitr.fwd_ret > 0).to_numpy(int)
    cols = {"p": [f"p__{h}" for h in heads], "z": [f"z__{h}__{k}" for h in heads for k in range(nf)],
            "x": [c for c in T.columns if c.startswith("x__")]}
    S = test[["date", "pair", "era", "fwd_ret"]].copy()
    S["fold"], S["model_p"] = fid, test["p__signal"].to_numpy(float)
    info = {"model": model, "fold": fid, "fit_rows": int(len(fitr)), "fit_up_share": float(y.mean())}
    for arm, kind, c in (("a", "linear", "p"), ("b", "linear", "z"), ("c", "tree", "z"), ("f", "linear", "x")):
        est = _model(kind, "classification").fit(fitr[cols[c]].to_numpy(float), y)
        S[arm] = est.predict_proba(test[cols[c]].to_numpy(float))[:, 1]
    S["d"], info["d"] = arm_d(fitr, test, heads, nf)
    S["e"], info["e"] = arm_e(fitr, test, heads, nf)
    for arm in ARMS:
        info[f"sd_{arm}"] = float(np.nanstd(S[arm]))
    S.to_parquet(DATA / f"scores_{model}_{fid}.parquet")
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits" / f"{model}_{fid}.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


# ---------------------------------------------------------------- judge
def judge() -> int:
    from research.model_check.core.baselines import day_permute
    from research.model_check.core.stats import Days, score_ci

    inst = {"capture": {}, "collapsed": [], "missing": []}
    for m in MODELS:
        for f in FOLDS:
            c, s = HERE / "capture" / f"{m}_{f}.json", DATA / f"scores_{m}_{f}.parquet"
            if not c.exists() or not s.exists():
                inst["missing"].append(f"{m}_{f}")
                continue
            inst["capture"][f"{m}_{f}"] = json.loads(c.read_text())["pass"]
            fi = json.loads((HERE / "fits" / f"{m}_{f}.json").read_text())
            for arm in ("d", "e"):
                if not fi[f"sd_{arm}"] > 1e-4:
                    inst["collapsed"].append(f"{m}_{f}_{arm}")
    if inst["missing"]:
        print(f"missing: {inst['missing']}")
        return 1
    S = {m: pd.concat([pd.read_parquet(DATA / f"scores_{m}_{f}.parquet") for f in FOLDS], ignore_index=True)
         for m in MODELS}
    live = {}
    for m in MODELS:
        g = S[m].sort_values(["date", "pair"]).reset_index(drop=True)
        for arm in ("d", "e"):
            for era in ("early", "late"):
                h = g[g.era == era].reset_index(drop=True)
                perm = day_permute(h[arm].to_numpy(float), h["date"], np.random.default_rng(1))
                r = score_ci(Days.of(h["date"]), perm, h.fwd_ret.to_numpy(float), "auc")
                live[f"{m}_{arm}_{era}"] = {"value": r["value"], "ci": r["ci"], "ok": bool(r["ci"][0] <= 0.5 <= r["ci"][1])}
    inst["liveness"] = live
    inst["pass"] = bool(all(inst["capture"].values()) and not inst["collapsed"] and all(v["ok"] for v in live.values()))
    (HERE / "instrument.json").write_text(json.dumps(inst, indent=1, default=str) + "\n")
    if not inst["pass"]:
        print("*** instrument failed -- INCONCLUSIVE, no AUC read")
        return 2

    res = {"instrument": "PASS", "models": {}}
    for m in MODELS:
        r = {}
        for era in ("early", "late"):
            g = S[m][S[m].era == era]
            days, fr = Days.of(g["date"]), g.fwd_ret.to_numpy(float)
            e = {arm: score_ci(days, g[arm].to_numpy(float), fr, "auc") for arm in (*ARMS, "model_p")}
            for arm in (*JUDGED, "model_p"):
                e[f"{arm}_minus_a"] = score_ci(days, g[arm].to_numpy(float), fr, "auc", against=(g["a"].to_numpy(float), 0.0))
            for arm in ("a", *JUDGED):
                e[f"{arm}_minus_f"] = score_ci(days, g[arm].to_numpy(float), fr, "auc", against=(g["f"].to_numpy(float), 0.0))
            for arm in (*ARMS, "model_p"):
                q = g[arm].rank(pct=True) > 0.9
                e[f"top_decile_bp_{arm}"] = float(g.loc[q, "fwd_ret"].mean() * 1e4)
            e["per_fold_auc"] = {arm: {f: float(score_ci(Days.of(h["date"]), h[arm].to_numpy(float), h.fwd_ret.to_numpy(float), "auc")["value"])
                                       for f, h in g.groupby("fold")} for arm in (*ARMS, "model_p")}
            r[era] = e
        v = {}
        for arm in JUDGED:
            d = [r[e][f"{arm}_minus_a"] for e in ("early", "late")]
            v[arm] = "INFORMATION_THERE" if all(x["value"] > 0 for x in d) and any(x["ci"][0] > 0 for x in d) else "NOT_THERE"
        r["verdict"] = v
        att = [json.loads((HERE / "fits" / f"{m}_{f}.json").read_text())["d"]["attention_weight_mean"] for f in FOLDS]
        r["d_attention_weight_mean"] = {h: float(np.mean([a[h] for a in att])) for h in att[0]}
        res["models"][m] = r
    prim, rep = res["models"]["mt2drs"]["verdict"], res["models"]["mt2d"]["verdict"]
    res["verdict"] = {arm: prim[arm] + (" (REPLICATED on mt2d)" if prim[arm] == rep[arm] == "INFORMATION_THERE" else "")
                      for arm in JUDGED}
    res["step2_eligible"] = [a for a in JUDGED if prim[a] == "INFORMATION_THERE"]
    (HERE / "result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    fm = lambda x: f"{x['value']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"
    md = ["# 074 head fusion: return AUC on the card test rows (fit on each fold's validation tail)", ""]
    names = {"a": "a linear on head probs (comparator)", "b": "b linear on summaries", "c": "c tree on summaries",
             "d": "d attention over heads", "e": "e attention across pairs", "f": "f linear on 32 inputs (ref)",
             "model_p": "trained signal head (card model)"}
    for m in MODELS:
        r = res["models"][m]
        md += [f"## {m}", "", "| scorer | early AUC | late AUC | minus a (early) | minus a (late) | top decile bp early / late |",
               "|---|---|---|---|---|---|"]
        for arm in (*ARMS, "model_p"):
            da = [fm(r[e][f"{arm}_minus_a"]) if f"{arm}_minus_a" in r[e] else "" for e in ("early", "late")]
            md.append(f"| {names[arm]} | {fm(r['early'][arm])} | {fm(r['late'][arm])} | {da[0]} | {da[1]} | "
                      f"{r['early'][f'top_decile_bp_{arm}']:+.1f} / {r['late'][f'top_decile_bp_{arm}']:+.1f} |")
        md += ["", "Verdict: " + ", ".join(f"{k} {v}" for k, v in r["verdict"].items()),
               "Arm d mean attention weight per head: " + ", ".join(f"{h} {w:.3f}" for h, w in r["d_attention_weight_mean"].items()), ""]
    md += ["Pre-registered verdict (mt2drs): " + ", ".join(f"{k} {v}" for k, v in res["verdict"].items()),
           f"Step 2 eligible: {res['step2_eligible'] or 'none'}"]
    (HERE / "result.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--model", choices=MODELS, required=True)
    f.add_argument("--fold", required=True)
    sp.add_parser("judge")
    a = ap.parse_args()
    if a.cmd == "fit":
        info = fit(a.model, a.fold)
        print(json.dumps({k: v for k, v in info.items() if k not in ("d",)} | {"d_best_epoch": info["d"]["best_epoch"]}, default=str))
        return 0
    return judge()


if __name__ == "__main__":
    raise SystemExit(main())
