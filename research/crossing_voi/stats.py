"""047 R7/R11: the stratified gain and its vectorised shift null, the forecast-split null, the break-even."""
from __future__ import annotations

import numpy as np

from research.indicator_voi import stats as S


N_STRATA = 10        # deciles (amended before registration: terciles let a return-sign proxy pass, test_stage1)


def strata(fwd: np.ndarray, k: int = N_STRATA) -> np.ndarray:
    """0..k-1 by rank of fwd (one era's trades), -1 where undefined."""
    out = np.full(len(fwd), -1, np.int8)
    ok = np.isfinite(fwd)
    if ok.sum() >= k:
        r = np.argsort(np.argsort(fwd[ok], kind="stable"), kind="stable")
        out[ok] = np.minimum((k * r) // ok.sum(), k - 1)
    return out


def terciles(fwd: np.ndarray) -> np.ndarray:
    return strata(fwd, 3)


def _strat(net: np.ndarray, B: np.ndarray, tert: np.ndarray) -> np.ndarray:
    """Row-wise stratified gain for keep-matrix B (k x n)."""
    acc = np.zeros(B.shape[0])
    wts = np.zeros(B.shape[0])
    for s in range(int(tert.max()) + 1 if len(tert) else 0):
        m = tert == s
        if not m.any():
            continue
        Bs, ns = B[:, m], net[m]
        k = Bs.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            g = (Bs @ ns) / k - ns.mean()
        okk = k > 0
        acc[okk] += m.sum() * g[okk]
        wts[okk] += m.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wts > 0, acc / wts, np.nan)


def stratified_gain(net: np.ndarray, keep: np.ndarray, tert: np.ndarray) -> float:
    return float(_strat(net.astype(np.float64), keep[None, :].astype(bool), tert)[0])


def nulls(nets: dict, bits: dict, terts: dict, u: dict, select: str, confirm) -> tuple[dict, dict]:
    """Raw and stratified null gains per confirm era; the kept side re-chosen on the shifted select era."""
    b = bits[select].astype(bool)
    B = b[S.shift_index(len(b), u[select])]
    m1, m0 = S._means(nets[select].astype(np.float64), B)
    d = np.where(m1 >= m0, 1, 0)
    raw, strat = {}, {}
    for e in confirm:
        net = nets[e].astype(np.float64)
        be = bits[e].astype(bool)
        Be = be[S.shift_index(len(be), u[e])]
        K = np.where(d[:, None] == 1, Be, ~Be)
        a1, a0 = S._means(net, Be)
        raw[e] = np.where(d == 1, a1, a0) - net.mean()
        strat[e] = _strat(net, K, terts[e])
    return raw, strat


def breakeven(ba: np.ndarray, margin: np.ndarray) -> float | None:
    """Largest BA on the curve at which margin (min over eras of median gain - p95) is <= 0, interpolated.
    ba descending with q; margin evaluated at each q. None if margin > 0 everywhere or <= 0 at q = 0."""
    if margin[0] <= 0:
        return None
    for i in range(1, len(ba)):
        if margin[i] <= 0:
            t = margin[i - 1] / (margin[i - 1] - margin[i])
            return float(ba[i - 1] + t * (ba[i] - ba[i - 1]))
    return float(ba[-1])
