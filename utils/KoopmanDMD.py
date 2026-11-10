"""Causal online Koopman / EDMD for 15m bars (study 050, research/koopman_dmd).

The dictionary psi_t is built causally from close / volume; the operator is fitted online with exponential
forgetting: A <- lam A + psi_t psi_{t-1}^T, G <- lam G + psi_{t-1} psi_{t-1}^T, K_t = A (G + rho I)^-1, rho = ridge_rel
tr(G)/n. Every bar: eigendecomposition of K_t (spectral radius, dominant mode, volatility mode, energies), the
k-step projection of the return observable, and the one-step prediction. A state carried between calls makes chunked
runs identical to a single pass; nothing uses future bars. A time gap or NaN breaks the (psi_{t-1}, psi_t) pairing
(no update across a gap).

Note (literature, 050): EDMD with a fixed dictionary IS a ridge VAR(1) on the lifted observables; Hankel-DMD on
returns only is an AR(p). Eigenvalues carry persistence / oscillation, not direction.

    dictionary "full" (n=10): u_t, u_{t-1}, u_{t-2}, u_{t-3}, u_t^2-1, u_{t-1}^2-1, m_t, v_t, u_t v_t, u_t m_t
      u = r / sigma_r (r = 1-bar log return), m = (log close - EMA48(log close)) / sigma_m, v = (log1p(volume) - mu_v) / sigma_v
    dictionary "ar" (n=4): u_t .. u_{t-3}
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

KS = np.array([4, 16, 48], np.int64)
HALF_LIFE = 960
RIDGE_REL = 1e-3
MIN_EFF = 480.0
COND_MAX = 1e8
PERIOD_CAP = 1e4
EMA_SPAN = 48


@njit(cache=True)
def _build(close, vol, bars, s_r, s_m, mu_v, s_v, full, prev_close, prev_bar, rbuf, ema, ema_ok):
    """Dictionary rows (T, n) with NaN where not yet defined; carried builder state."""
    T = len(close)
    n = 10 if full else 4
    out = np.full((T, n), np.nan)
    a = 2.0 / (EMA_SPAN + 1.0)
    for t in range(T):
        lc = math.log(close[t]) if close[t] > 0 else np.nan
        consecutive = prev_bar >= 0 and bars[t] - prev_bar == 1
        r = (lc - prev_close) if (consecutive and not np.isnan(prev_close) and not np.isnan(lc)) else np.nan
        if not consecutive:
            rbuf[:] = np.nan
        for i in range(3, 0, -1):
            rbuf[i] = rbuf[i - 1]
        rbuf[0] = r / s_r
        if not np.isnan(lc):
            if ema_ok:
                ema = a * lc + (1.0 - a) * ema
            else:
                ema = lc
                ema_ok = True
        out[t, 0:4] = rbuf[0:4]
        if full:
            u = rbuf[0]
            m = (lc - ema) / s_m if ema_ok else np.nan
            v = (math.log1p(vol[t]) - mu_v) / s_v if vol[t] >= 0 else np.nan
            out[t, 4] = u * u - 1.0
            out[t, 5] = rbuf[1] * rbuf[1] - 1.0
            out[t, 6] = m
            out[t, 7] = v
            out[t, 8] = u * v
            out[t, 9] = u * m
        prev_close = lc
        prev_bar = bars[t]
    return out, prev_close, prev_bar, rbuf, ema, ema_ok


@njit(cache=True)
def _dmd(Psi, bars, lam, ridge_rel, min_eff, cond_max, ks, sq_idx, A, G, psi_prev, has_prev, prev_bar, w_eff):
    T, n = Psi.shape
    nk = len(ks)
    kmax = ks.max()
    rho = np.full(T, np.nan)
    dmod = np.full(T, np.nan)
    dper = np.full(T, np.nan)
    ddamp = np.full(T, np.nan)
    dcomplex = np.full(T, np.nan)
    dshare = np.full(T, np.nan)
    vmod = np.full(T, np.nan)
    vamp = np.full(T, np.nan)
    proj = np.full((T, nk), np.nan)
    pred1 = np.full(T, np.nan)
    pred1_sq = np.full(T, np.nan)
    eig_re = np.full((T, n), np.nan)
    eig_im = np.full((T, n), np.nan)
    I = np.eye(n)
    for t in range(T):
        psi = Psi[t]
        valid = not np.isnan(psi).any()
        if valid and has_prev and bars[t] - prev_bar == 1:
            A = lam * A + np.outer(psi, psi_prev)
            G = lam * G + np.outer(psi_prev, psi_prev)
            w_eff = lam * w_eff + 1.0
        if valid and w_eff >= min_eff:
            tr = np.trace(G)
            Gr = G + (ridge_rel * tr / n) * I
            if np.linalg.cond(Gr) <= cond_max:
                K = A @ np.linalg.inv(Gr)
                w, V = np.linalg.eig(K.astype(np.complex128))
                mods = np.abs(w)
                key = mods + 1e-12 * (w.imag >= 0)
                j = np.argmax(key)
                lam_d = w[j]
                rho[t] = mods.max()
                dmod[t] = mods[j]
                ang = abs(math.atan2(lam_d.imag, lam_d.real))
                dper[t] = 2.0 * math.pi / ang if ang > 1e-9 else PERIOD_CAP
                if dper[t] > PERIOD_CAP:
                    dper[t] = PERIOD_CAP
                ddamp[t] = -math.log(mods[j]) if mods[j] > 0 else np.nan
                dcomplex[t] = 1.0 if (abs(lam_d.imag) > 1e-12 and lam_d.imag > 0) else 0.0
                b = np.linalg.solve(V, psi.astype(np.complex128))
                en = np.empty(n)
                for i in range(n):
                    en[i] = abs(b[i]) * math.sqrt((np.abs(V[:, i]) ** 2).sum())
                s = en.sum()
                dshare[t] = en[j] / s if s > 0 else np.nan
                if len(sq_idx):
                    best, bi = -1.0, -1
                    for i in range(n):
                        tot = (np.abs(V[:, i]) ** 2).sum()
                        sh = 0.0
                        for q in sq_idx:
                            sh += abs(V[q, i]) ** 2
                        sh = sh / tot if tot > 0 else 0.0
                        if sh > best:
                            best, bi = sh, i
                    vmod[t] = mods[bi]
                    vamp[t] = abs(b[bi])
                for i in range(n):
                    eig_re[t, i] = w[i].real
                    eig_im[t, i] = w[i].imag
                x = psi.copy()
                cum = 0.0
                c = 0
                for k in range(1, kmax + 1):
                    x = K @ x
                    if k == 1:
                        pred1[t] = x[0]
                        if len(sq_idx):
                            pred1_sq[t] = x[sq_idx[0]]
                    cum += x[0]
                    if c < nk and k == ks[c]:
                        proj[t, c] = cum
                        c += 1
        psi_prev = psi.copy()
        has_prev = valid
        prev_bar = bars[t]
    return (rho, dmod, dper, ddamp, dcomplex, dshare, vmod, vamp, proj, pred1, pred1_sq, eig_re, eig_im,
            A, G, psi_prev, has_prev, prev_bar, w_eff)


@dataclass
class DMDState:
    A: np.ndarray
    G: np.ndarray
    psi_prev: np.ndarray
    has_prev: bool
    prev_bar: int
    w_eff: float
    prev_close: float
    b_prev_bar: int
    rbuf: np.ndarray
    ema: float
    ema_ok: bool


def run(close, volume, bars, scales: dict, kind: str = "full", state: DMDState | None = None,
        half_life: float = HALF_LIFE, ridge_rel: float = RIDGE_REL) -> tuple[dict, DMDState]:
    full = kind == "full"
    n = 10 if full else 4
    if state is None:
        state = DMDState(np.zeros((n, n)), np.zeros((n, n)), np.zeros(n), False, -1, 0.0,
                         np.nan, -1, np.full(4, np.nan), 0.0, False)
    Psi, pc, pb, rbuf, ema, ema_ok = _build(np.asarray(close, float), np.asarray(volume, float), np.asarray(bars, np.int64),
                                            scales["s_r"], scales["s_m"], scales["mu_v"], scales["s_v"], full,
                                            state.prev_close, state.b_prev_bar, state.rbuf.copy(), state.ema, state.ema_ok)
    lam = 0.5 ** (1.0 / half_life)
    sq = np.array([4, 5], np.int64) if full else np.zeros(0, np.int64)
    (rho, dmod, dper, ddamp, dcx, dsh, vmod, vamp, proj, p1, p1sq, ere, eim, A, G, pp, hp, pb2, we) = _dmd(
        Psi, np.asarray(bars, np.int64), lam, ridge_rel, MIN_EFF, COND_MAX, KS, sq, state.A.copy(), state.G.copy(),
        state.psi_prev.copy(), state.has_prev, state.prev_bar, state.w_eff)
    out = {"u": Psi[:, 0], "spectral_radius": rho, "dom_modulus": dmod, "dom_log_period": np.log(dper),
           "dom_damping": ddamp, "dom_complex": dcx, "dom_energy_share": dsh, "vol_mode_modulus": vmod,
           "vol_mode_amp": vamp, "pred1_u": p1, "pred1_sq": p1sq, "eig_re": ere, "eig_im": eim}
    for i, k in enumerate(KS):
        out[f"proj_{k}"] = proj[:, i] * scales["s_r"]
    if full:
        out["sq"] = Psi[:, 4]
    return out, DMDState(A, G, pp, hp, pb2, we, pc, pb, rbuf, ema, ema_ok)
