"""059 required skill (FR-015-017, research R6): an AUC-matched degraded oracle, valued offline and long-only.
Direction labels: top-q non-overlapping entries per pair and fold, entry open[t+1], exit close[t+h], -10 bp.
Volatility labels: keep the top half of w_free width-book trades by score at the signal bar, minus the all-trade mean.
The break-even AUC is where the value curve first crosses 0 from below; CI from day-block draws."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.fld import design as DZ
from research.fld import runner as R


D_PERFECT = 8.0


def separation(auc: float) -> float:
    return D_PERFECT if auc >= 1.0 else float(np.sqrt(2) * norm.ppf(auc))


def degraded(y: np.ndarray, auc: float, rng) -> np.ndarray:
    """s = d * y + N(0, 1): AUC Phi(d / sqrt(2)) of s against binary y (AUC 1.0: d = 8)."""
    return separation(auc) * y + rng.normal(size=len(y))


def degraded3(y3: np.ndarray, auc: float, rng) -> np.ndarray:
    """direction labels (amendment 3): s = (d / 2) * (1[BUY] - 1[SELL]) + N(0, 1) on every bar; hold bars carry no
    information, and BUY-vs-SELL AUC = Phi(d / sqrt(2))."""
    sgn = (y3 == 2).astype(float) - (y3 == 0).astype(float)
    return 0.5 * separation(auc) * sgn + rng.normal(size=len(y3))


def keep_rates(y: np.ndarray, auc: float) -> np.ndarray:
    """exact expected keep rate of each trade when the top half by s = d * y + N(0, 1) is kept (amendment 3): the
    median m solves q1 Phi(d - m) + q0 Phi(-m) = 1/2."""
    from scipy.optimize import brentq

    d = separation(auc)
    q1 = float(np.mean(y))
    if q1 in (0.0, 1.0) or d == 0:
        return np.full(len(y), 0.5)
    f = lambda m: q1 * norm.cdf(d - m) + (1 - q1) * norm.cdf(-m) - 0.5
    m = brentq(f, -20, 20)
    return np.where(y > 0, norm.cdf(d - m), norm.cdf(-m))


def entries(s: np.ndarray, q: float, h: int) -> np.ndarray:
    """indices (into one pair-fold's chronological bars) of top-q, non-overlapping entries."""
    if len(s) == 0 or q <= 0:
        return np.array([], int)
    cut = np.quantile(s, 1 - q)
    cand = np.flatnonzero(s >= cut)
    out, free = [], -1
    for i in cand:
        if i > free:
            out.append(i)
            free = i + h
    return np.asarray(out, int)


def break_even(levels: np.ndarray, values: np.ndarray) -> float:
    """first upward crossing of 0 by linear interpolation; nan if the curve never reaches 0."""
    v = np.asarray(values, float)
    ok = np.flatnonzero(v >= 0)
    if not len(ok):
        return float("nan")
    i = ok[0]
    if i == 0:
        return float(levels[0])
    x0, x1, y0, y1 = levels[i - 1], levels[i], v[i - 1], v[i]
    return float(x0 + (0 - y0) * (x1 - x0) / (y1 - y0))


def _curve_ci(levels, D_num, D_den, val_fn):
    """per-draw curves -> per-draw break-even -> percentile CI."""
    from research.model_check.core.stats import ci

    with np.errstate(invalid="ignore", divide="ignore"):
        curves = val_fn(D_num, D_den)                      # (draws, levels)
    be = np.array([break_even(levels, c) for c in curves])
    return ci(be), float(np.mean(np.isnan(be)))


def run_label(lab, era: str, wt: pd.DataFrame | None = None) -> dict:
    from research.model_check.core.stats import Days, ci

    pre = R.prereg()
    o = pre["oracle"]
    levels = np.asarray(o["auc_grid"], float)
    seeds = int(o["seeds"])
    cost = float(pre["cost_bp"])
    F = DZ.future()
    folds = [f for f in R.folds() if f["era"] == era]
    h = lab.h
    if lab.type == "direction":
        # per (fold, pair): known test bars in order, class-2 flag, trade return, mkt_rel, training share q
        blocks, n_pos = [], 0
        for f in folds:
            tr_mask, te_mask = DZ.masks(f, F, 96, 1)
            ytr_all = []
            for p in F:
                y = lab.for_fold(f["fold_id"], F[p])
                ytr_all.append(y[tr_mask[p] & (y >= 0)])
                m = te_mask[p] & (y >= 0) & np.isfinite(F[p][f"tr_{h}"].to_numpy(float))
                idx = np.flatnonzero(m)
                blocks.append({"fold": f["fold_id"], "y": y[idx].astype(float), "idx": idx,
                               "tr": F[p][f"tr_{h}"].to_numpy(float)[idx],
                               "mrel": F[p][f"mkt_rel_{min(h, 48)}"].to_numpy(float)[idx] if h in (8, 16, 48) else None,
                               "date": pd.DatetimeIndex(F[p]["date"])[idx]})
                n_pos += int((y[idx] == 2).sum())
            yt = np.concatenate(ytr_all)
            q = min(float((yt == 2).mean()) if len(yt) else 0.0, 0.10)
            for b in blocks:
                if b["fold"] == f["fold_id"]:
                    b["q"] = q
        if n_pos < 200:
            return {"label": lab.name, "era": era, "status": "insufficient_events", "positives": n_pos}
        all_dates = pd.Series(np.concatenate([b["date"] for b in blocks]))
        days = Days.of(all_dates)
        day_of = {d: i for i, d in enumerate(np.unique(all_dates.dt.floor("D").to_numpy()))}
        for b in blocks:
            b["di"] = np.array([day_of[x] for x in b["date"].floor("D").to_numpy()], int)
        Dn = np.zeros((len(levels), days.W.shape[1])); Dc = np.zeros_like(Dn); Dm = np.zeros_like(Dn)
        trades_per_day = []
        for li, a in enumerate(levels):
            rng = np.random.default_rng(1000 + li)
            for _ in range(seeds):
                for b in blocks:
                    s = degraded3(b["y"], a, rng)
                    e = entries(s, b["q"], h)
                    if not len(e):
                        continue
                    di = b["di"][e]
                    np.add.at(Dn[li], di, 1e4 * b["tr"][e] - cost)
                    np.add.at(Dc[li], di, 1.0)
                    if b["mrel"] is not None:
                        np.add.at(Dm[li], di, np.nan_to_num(b["mrel"][e]))
            trades_per_day.append(float(Dc[li].sum() / seeds / max(len(day_of), 1)))
        tot_n, tot_c = Dn.sum(axis=1), Dc.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            value = tot_n / tot_c
        W = days.W
        ci_be, frac_none = _curve_ci(levels, W @ Dn.T, W @ Dc.T, lambda a, b: a / b)
        curve = [{"auc": float(a), "value_bp": round(float(v), 3), "trades_per_day": round(t, 3),
                  **({"mkt_rel": round(float(Dm[i].sum() / max(tot_c[i], 1)), 4)} if blocks[0]["mrel"] is not None else {})}
                 for i, (a, v, t) in enumerate(zip(levels, value, trades_per_day))]
        valuation = "entries"
    else:
        wt = wt if wt is not None else _wt()
        rows = []
        for f in folds:
            m = (wt["fold_id"] == f["fold_id"]).to_numpy()
            for p, g in wt[m].groupby("pair"):
                y = lab.for_fold(f["fold_id"], F[p])
                pos = pd.DatetimeIndex(F[p]["date"]).get_indexer(pd.DatetimeIndex(g["signal"]))
                yy = np.where(pos >= 0, y[np.maximum(pos, 0)], -1)
                gg = g[yy >= 0].copy()
                gg["y"] = (yy[yy >= 0] == 2).astype(float)
                rows.append(gg)
        T = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        if len(T) < 100:
            return {"label": lab.name, "era": era, "status": "insufficient_events", "trades": int(len(T))}
        days = Days.of(T["signal"])
        pr = 1e4 * T["profit_ratio"].to_numpy(float)
        Dk = np.zeros((len(levels), days.W.shape[1])); Dkp = np.zeros_like(Dk)
        Dp = days.sums(np.column_stack([pr, np.ones(len(pr))]))
        for li, a in enumerate(levels):
            k = np.zeros(len(T))
            for fid in T["fold_id"].unique():
                m = (T["fold_id"] == fid).to_numpy()
                k[m] = keep_rates(T["y"].to_numpy(float)[m], a)
            S = days.sums(np.column_stack([k * pr, k]))
            Dkp[li], Dk[li] = S[:, 0], S[:, 1]
        base = Dp[:, 0].sum() / Dp[:, 1].sum()
        value = Dkp.sum(axis=1) / Dk.sum(axis=1) - base
        W = days.W
        Pn, Pc = W @ Dp[:, 0], W @ Dp[:, 1]
        ci_be, frac_none = _curve_ci(levels, W @ Dkp.T, W @ Dk.T, lambda a, b: a / b - (Pn / Pc)[:, None])
        curve = [{"auc": float(a), "value_bp": round(float(v), 3)} for a, v in zip(levels, value)]
        valuation = "width_book_filter"
    be = break_even(levels, value)
    status = "no_ceiling" if not np.isfinite(value[-1]) or value[-1] <= 0 else "ok"
    return {"label": lab.name, "era": era, "status": status, "valuation": valuation, "curve": curve,
            "perfect_value_bp": round(float(value[-1]), 3), "random_value_bp": round(float(value[0]), 3),
            "break_even_auc": {"value": None if not np.isfinite(be) else round(be, 4), "ci": ci_be,
                               "draws_never_break_even": round(frac_none, 4)}}


def _wt():
    from research.fld.skill import width_trades

    return width_trades()


def out_path(era: str, label: str):
    return R.RESULTS / "oracle" / era / f"{label}.json"


def run(labels: list, era: str) -> int:
    wt = None
    for lab in labels:
        p = out_path(era, lab.name)
        if p.exists():
            continue
        if lab.type == "volatility" and wt is None:
            wt = _wt()
        r = run_label(lab, era, wt)
        R.write_json(p, r)
        print(f"   oracle {era} {lab.name}: {r['status']} break-even {r.get('break_even_auc', {}).get('value')} "
              f"perfect {r.get('perfect_value_bp')} random {r.get('random_value_bp')}", flush=True)
    return 0
