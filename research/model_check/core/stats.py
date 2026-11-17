"""057 model check: skill metrics with calendar-day block bootstrap CIs (research.md R5).

Bars that share a forward window are dependent, so CIs resample calendar days (2,000 draws, seed 1). To keep
re-scoring fast on ~1.3 M bars, every metric is written as a function of per-day sums: ranks are computed once on
the scored sample (so the point estimate is the exact Spearman / AUC / balanced accuracy), and each bootstrap draw
re-weights the days by how often they were drawn. Paired differences use the same draws for both scorers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata


DRAWS, SEED = 2000, 1
CHANCE = {"rank_ic": 0.0, "auc": 0.5, "bal_acc": 0.5}


def ci(x: np.ndarray) -> list[float]:
    """The repo's percentile CI (research/zlema_target/innov.py:ci)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return [float("nan"), float("nan")]
    return [round(float(np.percentile(x, q)), 5) for q in (2.5, 97.5)]


@dataclass
class Days:
    """Day index of each bar and the bootstrap weight matrix W (draws x days)."""
    index: np.ndarray          # per bar: 0..D-1
    W: np.ndarray              # (draws, D) counts

    @classmethod
    def of(cls, dates: pd.Series, draws: int = DRAWS, seed: int = SEED) -> Days:
        day = pd.to_datetime(dates, utc=True).dt.floor("D").to_numpy()
        uniq, idx = np.unique(day, return_inverse=True)
        D = len(uniq)
        pick = np.random.default_rng(seed).integers(0, D, size=(draws, D))
        W = np.zeros((draws, D), dtype=np.float64)
        np.add.at(W, (np.repeat(np.arange(draws), D), pick.ravel()), 1.0)
        return cls(idx, W)

    def sums(self, cols: np.ndarray) -> np.ndarray:
        """per-day sums of each column: (D, k)."""
        D = self.W.shape[1]
        out = np.zeros((D, cols.shape[1]))
        np.add.at(out, self.index, cols)
        return out

    def subset(self, mask: np.ndarray) -> Days:
        return Days(self.index[mask], self.W)


def _corr(t: np.ndarray) -> np.ndarray:
    n, sx, sy, sxx, syy, sxy = (t[..., i] for i in range(6))
    den = np.sqrt(np.maximum(n * sxx - sx ** 2, 0) * np.maximum(n * syy - sy ** 2, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (n * sxy - sx * sy) / den, np.nan)


def _rank_ic_stats(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    rp, ry = rankdata(p), rankdata(y)
    return np.column_stack([np.ones_like(rp), rp, ry, rp * rp, ry * ry, rp * ry])


def _auc_stats(s: np.ndarray, yb: np.ndarray) -> np.ndarray:
    r = rankdata(s)
    pos = yb.astype(float)
    return np.column_stack([pos, 1.0 - pos, r * pos])


def _auc(t: np.ndarray, n_total: np.ndarray) -> np.ndarray:
    n1, n0, rs = t[..., 0], t[..., 1], t[..., 2]
    # ranks are global (1..N); the Mann-Whitney U from global ranks of a re-weighted sample is approximated by
    # rescaling to the draw's size, exact at the point estimate (weights all 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = (n1 + n0) / n_total
        u = rs * scale - n1 * (n1 + 1) / 2
        return np.where((n1 > 0) & (n0 > 0), u / (n1 * n0), np.nan)


def _bal_stats(pred_pos: np.ndarray, y_pos: np.ndarray) -> np.ndarray:
    a, b = pred_pos.astype(float), y_pos.astype(float)
    return np.column_stack([a * b, (1 - a) * b, (1 - a) * (1 - b), a * (1 - b)])   # tp, fn, tn, fp


def _bal(t: np.ndarray) -> np.ndarray:
    tp, fn, tn, fp = (t[..., i] for i in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (tp / (tp + fn) + tn / (tn + fp))


class Metric:
    """A metric as (per-bar stats builder, aggregator). value(stats) at weights 1; draws(stats) via W."""

    def __init__(self, name: str):
        self.name = name

    def stats(self, score: np.ndarray, outcome: np.ndarray, threshold: float = 0.0) -> np.ndarray:
        if self.name == "rank_ic":
            return _rank_ic_stats(score, outcome)
        if self.name == "auc":
            return _auc_stats(score, outcome > 0)
        if self.name == "bal_acc":
            return _bal_stats(score > threshold, outcome > 0)
        raise ValueError(self.name)

    def agg(self, t: np.ndarray, n_total: int) -> np.ndarray:
        if self.name == "rank_ic":
            return _corr(t)
        if self.name == "auc":
            return _auc(t, np.asarray(float(n_total)))
        return _bal(t)


def score_ci(days: Days, score: np.ndarray, outcome: np.ndarray, metric: str, threshold: float = 0.0,
             against: tuple[np.ndarray, float] | None = None) -> dict:
    """value + CI of `metric` for `score` vs `outcome`; with `against` = (other score, its threshold) the value and
    CI are of the paired difference score - other on the same draws. NaN bars are dropped (for both scorers)."""
    m = Metric(metric)
    ok = np.isfinite(score) & np.isfinite(outcome)
    if against is not None:
        ok &= np.isfinite(against[0])
    n = int(ok.sum())
    if n < 3 or np.nanstd(score[ok]) == 0 or np.nanstd(outcome[ok]) == 0:
        return {"metric": metric, "value": float("nan"), "ci": [float("nan"), float("nan")], "n_bars": n,
                "status": "unavailable:too_few_or_constant"}
    d = days.subset(ok)
    s = d.sums(m.stats(score[ok], outcome[ok], threshold))
    full, draws = m.agg(s.sum(axis=0), n), m.agg(d.W @ s, n)
    if against is not None:
        if np.std(against[0][ok]) == 0:
            return {"metric": metric, "value": float("nan"), "ci": [float("nan"), float("nan")], "n_bars": n,
                    "status": "unavailable:constant_baseline"}
        s2 = d.sums(m.stats(against[0][ok], outcome[ok], against[1]))
        full, draws = full - m.agg(s2.sum(axis=0), n), draws - m.agg(d.W @ s2, n)
    return {"metric": metric, "value": round(float(full), 5), "ci": ci(draws), "n_bars": n,
            "n_days": len(np.unique(d.index)), "status": "ok"}


def decile_table(days: Days, score: np.ndarray, outcome_bp: np.ndarray, fold: np.ndarray, cost_bp: float) -> dict:
    """deciles formed within each fold, pooled: per decile mean gross / net (bp) + n; monotonicity = Spearman of
    decile index vs decile mean (point); top-decile net mean with day-bootstrap CI."""
    ok = np.isfinite(score) & np.isfinite(outcome_bp)
    k = np.full(len(score), -1)
    for f in np.unique(fold[ok]):
        m = ok & (fold == f)
        if m.sum() >= 10:
            k[m] = np.minimum((rankdata(score[m]) - 1) * 10 // m.sum(), 9).astype(int)
    rows = []
    for q in range(10):
        m = k == q
        g = float(np.mean(outcome_bp[m])) if m.any() else float("nan")
        rows.append({"k": q + 1, "n": int(m.sum()), "gross_bp": round(g, 3), "net_bp": round(g - cost_bp, 3)})
    means = np.array([r["gross_bp"] for r in rows])
    good = np.isfinite(means)
    mono = float(pd.Series(np.arange(10)[good]).corr(pd.Series(means[good]), method="spearman")) if good.sum() > 2 \
        else float("nan")
    top = k == 9
    if top.sum() >= 3:
        d = days.subset(top)
        s = d.sums(np.column_stack([np.ones(top.sum()), outcome_bp[top]]))
        tot = s.sum(axis=0)
        draws = (d.W @ s)
        with np.errstate(invalid="ignore", divide="ignore"):
            dm = draws[:, 1] / draws[:, 0] - cost_bp
        top_net = {"value": round(float(tot[1] / tot[0] - cost_bp), 3), "ci": ci(dm)}
    else:
        top_net = {"value": float("nan"), "ci": [float("nan"), float("nan")]}
    return {"deciles": rows, "monotonicity": round(mono, 4), "top_decile_net_bp": top_net}


def calibration_slope(score: np.ndarray, outcome: np.ndarray) -> float:
    ok = np.isfinite(score) & np.isfinite(outcome)
    if ok.sum() < 3 or np.std(score[ok]) == 0:
        return float("nan")
    return round(float(np.polyfit(score[ok], outcome[ok], 1)[0]), 6)
