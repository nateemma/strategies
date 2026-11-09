"""045 T005: the pre-registered rules as pure functions (no I/O)."""
from __future__ import annotations

import numpy as np

from research.indicator_voi import common as C


def threshold(delta: np.ndarray) -> float:
    """Pooled median of the change over matched trades (no P&L)."""
    d = delta[np.isfinite(delta)]
    return float(np.median(d)) if len(d) else float("nan")


def bits(delta: np.ndarray, thr: float) -> np.ndarray:
    """1/0 where matched, -1 where not."""
    out = np.full(len(delta), -1, np.int8)
    ok = np.isfinite(delta)
    out[ok] = (delta[ok] > thr).astype(np.int8)
    return out


def eligibility(bit: np.ndarray, era: np.ndarray, tag: str) -> tuple[bool, str | None, dict, float]:
    """(eligible, reason, matched share per era, minority share)."""
    shares = {e: float((bit[era == e] >= 0).mean()) if (era == e).any() else 0.0 for e in C.ERAS}
    m = bit[bit >= 0]
    minority = float(min(m.mean(), 1 - m.mean())) if len(m) else 0.0
    if tag == "calendar":
        return False, "calendar", shares, minority
    if min(shares.values()) < C.MIN_MATCHED:
        return False, "coverage", shares, minority
    if minority < C.MIN_MINORITY:
        return False, "degenerate", shares, minority
    return True, None, shares, minority


def choose_direction(net: np.ndarray, bit: np.ndarray) -> int:
    """Bit value with the higher mean net (ties -> 1); inputs are one era's matched trades."""
    m1 = net[bit == 1].mean() if (bit == 1).any() else -np.inf
    m0 = net[bit == 0].mean() if (bit == 0).any() else -np.inf
    return 1 if m1 >= m0 else 0


def gain(net: np.ndarray, keep: np.ndarray) -> float:
    """Mean net of the kept trades minus the mean of all (one era's matched trades)."""
    if not keep.any():
        return float("nan")
    return float(net[keep].mean() - net.mean())


def shift_u(n_shifts: int = C.N_SHIFTS, seed: int = C.SEED) -> dict[str, np.ndarray]:
    """One U(0,1) draw per era and shift, shared by every column."""
    rng = np.random.default_rng(seed)
    return {e: rng.random(n_shifts) for e in C.ERAS}


def shift_index(n: int, u: np.ndarray) -> np.ndarray:
    """(n_shifts, n) gather index of a circular shift s = 1 + floor(u (n - 1))."""
    s = 1 + np.floor(u * (n - 1)).astype(np.int64)
    return (np.arange(n)[None, :] - s[:, None]) % n


def _means(net: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise mean of net where B (bool k x n) and where ~B."""
    n1 = B.sum(1)
    s1 = B @ net
    tot = net.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        return s1 / n1, (tot - s1) / (len(net) - n1)


def shift_null(nets: dict[str, np.ndarray], bitsd: dict[str, np.ndarray], u: dict[str, np.ndarray],
               select: str = C.SELECT_ERA, confirm=C.CONFIRM, rechoose: bool = True, d_fixed: int | None = None) -> dict[str, np.ndarray]:
    """Null gains per era. `nets`/`bitsd`: one era's matched trades in time order. With `rechoose` the
    direction is re-chosen on the shifted `select` era for every shift; otherwise `d_fixed` is used."""
    k = len(next(iter(u.values())))
    if rechoose:
        b = bitsd[select].astype(bool)
        B = b[shift_index(len(b), u[select])]
        m1, m0 = _means(nets[select].astype(np.float64), B)
        d = np.where(m1 >= m0, 1, 0)
    else:
        d = np.full(k, d_fixed)
    out = {}
    for e in confirm:
        net = nets[e].astype(np.float64)
        b = bitsd[e].astype(bool)
        B = b[shift_index(len(b), u[e])]
        m1, m0 = _means(net, B)
        out[e] = np.where(d == 1, m1, m0) - net.mean()
    return out


def percentile_rank(obs: float, null: np.ndarray) -> float:
    null = null[np.isfinite(null)]
    return float((null < obs).mean()) if len(null) and np.isfinite(obs) else float("nan")


def stratified_gain(net: np.ndarray, keep: np.ndarray, fwd: np.ndarray) -> float:
    ok = np.isfinite(fwd)
    tot, acc = 0, 0.0
    for s in (fwd[ok] > 0, fwd[ok] <= 0):
        n_, k_ = net[ok][s], keep[ok][s]
        if k_.any() and len(n_):
            acc += len(n_) * (n_[k_].mean() - n_.mean())
            tot += len(n_)
    return float(acc / tot) if tot else float("nan")


def balanced_accuracy(y: np.ndarray, yhat: np.ndarray) -> float:
    y, yhat = y.astype(bool), yhat.astype(bool)
    if not y.any() or y.all():
        return float("nan")
    return float(0.5 * ((yhat[y]).mean() + (~yhat[~y]).mean()))
