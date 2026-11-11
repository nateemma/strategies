"""053 part 3b: pair-agnostic historical cost model from binance.us 15m OHLCV (preregistration_cost_ohlc.json).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.cost_ohlc [--amend1]

--amend1 (preregistration_cost_ohlc_amend1.json): candidates V+Z / V+F (zero-return / flat-candle share)
-> results/cost_ohlc_amend1.json.
--amend2 (preregistration_cost_ohlc_amend2.json): candidates N / V+N / V+S (binance.us trade counts)
-> results/cost_ohlc_amend2.json.

Needs results/cost_live_rows.feather (from cost.py). -> results/cost_ohlc.json.
Every input at time T uses candles closed before T (date <= T - 15 min).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.depth_gate import common as C
from research.depth_gate import sizer as Z

OHLCV = C.STRAT.parent / "data" / "binanceus"
W, REF, TOL, YEARS = 96, 900, 5.0, 3.68
MODELS = {"V": ("qv",), "AR": ("ar",), "CS": ("cs",), "AR+V": ("ar", "qv"), "CS+V": ("cs", "qv")}
MODELS_AMEND1 = {"V+Z": ("qv", "z"), "V+F": ("qv", "f")}
MODELS_AMEND2 = {"N": ("n",), "V+N": ("qv", "n"), "V+S": ("qv", "s")}
FLOOR = {"z": 0.01, "f": 0.01, "n": 1.0, "s": 1.0}
COLS = ["ar", "cs", "qv", "z", "f", "n", "s"]
US_RAW, US_EXT = C.EXTERNAL / "us_spot", C.EXTERNAL / "us_spot_ext"


def trade_counts(sym: str) -> pd.Series:
    """Number of trades per 15m candle (kline index 8), indexed by candle open time; the extension wins."""
    out = {}
    for f in (US_RAW / sym / "klines.jsonl", US_EXT / sym / "klines.jsonl"):
        if f.is_file():
            for line in f.read_text().splitlines():
                if line.strip():
                    for r in json.loads(line):
                        out[int(r[0])] = float(r[8])
    s = pd.Series(out).sort_index()
    s.index = pd.to_datetime(s.index, unit="ms", utc=True).as_unit("ns")
    return s
K = 3 - 2 * np.sqrt(2)


def estimators(o: pd.DataFrame, nt: pd.Series | None = None) -> pd.DataFrame:
    """Rolling AR / CS spread estimates and qv24 at each candle (inclusive of that candle); index = candle date."""
    lh, ll, lc = np.log(o.high), np.log(o.low), np.log(o.close)
    eta = (lh + ll) / 2
    ar2 = 4 * (lc.shift(1) - eta.shift(1)) * (lc.shift(1) - eta)
    ar = np.sqrt(ar2.rolling(W, min_periods=W // 2).mean().clip(lower=0))
    beta = (lh - ll) ** 2 + ((lh - ll) ** 2).shift(1)
    gamma = (np.maximum(lh, lh.shift(1)) - np.minimum(ll, ll.shift(1))) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / K - np.sqrt(gamma / K)
    s = (2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))).clip(lower=0)
    cs = s.rolling(W, min_periods=W // 2).mean()
    qv = (o.volume * o.close).rolling(W, min_periods=W // 2).sum()
    z = (o.close == o.close.shift(1)).astype(float).rolling(W, min_periods=W // 2).mean()
    fl = (o.high == o.low).astype(float).rolling(W, min_periods=W // 2).mean()
    if nt is not None:
        cnt = pd.Series(nt.reindex(pd.DatetimeIndex(o.date).as_unit("ns")).to_numpy(float))
        n = cnt.rolling(W, min_periods=W // 2).sum()
    else:
        n = pd.Series(np.nan, index=o.index)
    sz = qv / n.where(n > 0)
    return pd.DataFrame({"ar": (ar * 1e4 / 2).to_numpy(), "cs": (cs * 1e4 / 2).to_numpy(), "qv": qv.to_numpy(),
                         "z": z.to_numpy(), "f": fl.to_numpy(), "n": n.to_numpy(), "s": sz.to_numpy()},
                        index=pd.DatetimeIndex(o.date).as_unit("ns"))   # half-spreads in bps


def est_table() -> dict:
    out = {}
    for f in sorted(OHLCV.glob("*_USDT-15m.feather")):
        sym = f.name.split("-")[0].replace("_", "")
        if sym not in [s for s in C.SYMS if s != "BTCUSDT"]:
            continue
        o = pd.read_feather(f)
        o["date"] = pd.to_datetime(o["date"], utc=True)
        e = estimators(o.sort_values("date").reset_index(drop=True), trade_counts(sym))
        e.index = e.index + pd.Timedelta(minutes=15)          # value usable at the candle's CLOSE time
        out[sym] = e
    return out


def lookup(est: dict, syms, times) -> pd.DataFrame:
    rows = np.full((len(syms), len(COLS)), np.nan)
    syms, times = np.asarray(syms), pd.DatetimeIndex(times)
    for sym in np.unique(syms):
        idx = np.flatnonzero(syms == sym)
        e = est[sym]
        pos = e.index.searchsorted(times[idx], side="right") - 1      # last candle closed at or before T
        ok = pos >= 0
        rows[idx[ok]] = e.to_numpy(float)[pos[ok]]
    return pd.DataFrame(rows, columns=COLS)


def design(df, cols):
    x = [np.ones(len(df))] + [np.log(np.maximum(df[c].to_numpy(float), FLOOR.get(c, 0.1))) for c in cols]
    return np.column_stack(x)


def fit_hs(snap, cols):
    return np.linalg.lstsq(design(snap, cols), np.log(np.maximum(snap.hs.to_numpy(float), 0.1)), rcond=None)[0]


def pred_hs(df, cols, coef):
    return np.exp(design(df, cols) @ coef)


def fit_impact(rows):
    imp = rows.cost - rows.hs
    lp = np.log(rows.stake / rows.qv)
    ok = np.isfinite(lp)
    b = pd.qcut(lp[ok], 20, duplicates="drop")
    g = pd.DataFrame({"lp": lp[ok], "imp": imp[ok]}).groupby(b, observed=True).median()
    g = g[g.imp > 0]
    gam, lk = np.polyfit(g.lp, np.log(g.imp), 1)
    return float(lk), float(gam)


def pred_imp(stake, qv, lk, gam):
    p = np.asarray(stake, float) / np.asarray(qv, float)
    return np.where(np.isfinite(p) & (p > 0), np.exp(lk) * p ** gam, 0.0)


def fit_all(rows, cols):
    snap = rows.drop_duplicates(["sym", "time"])
    return fit_hs(snap, cols), fit_impact(rows)


def predict(rows, cols, m):
    coef, (lk, gam) = m
    return pred_hs(rows, cols, coef) + pred_imp(rows.stake, rows.qv, lk, gam)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    amend = "--amend1" in argv
    amend2 = "--amend2" in argv
    models = MODELS_AMEND2 if amend2 else MODELS_AMEND1 if amend else MODELS
    need = sorted({c for cols in models.values() for c in cols} | {"qv"})
    est = est_table()
    r = pd.read_feather(C.RESULTS / "cost_live_rows.feather")
    r = pd.concat([r.reset_index(drop=True), lookup(est, r.sym, r.time)], axis=1).dropna(subset=need)
    res = {"n_rows": len(r), "models": {}}
    syms = sorted(r.sym.unique())
    for name, cols in models.items():
        errs = {}
        for s in syms:
            m = fit_all(r[r.sym != s], cols)
            t9 = r[(r.sym == s) & (r.stake == REF)]
            errs[s] = float(np.median(np.abs(predict(t9, cols, m) - t9.cost)))
        pooled = []
        for s in syms:
            m = fit_all(r[r.sym != s], cols)
            t9 = r[(r.sym == s) & (r.stake == REF)]
            pooled.append(np.abs(predict(t9, cols, m) - t9.cost))
        res["models"][name] = {"lopo_pooled_mae900": round(float(np.median(np.concatenate(pooled))), 3),
                               "lopo_pair_mae900": {k: round(v, 2) for k, v in errs.items()},
                               "pairs_within_tol": int(sum(v <= TOL for v in errs.values()))}
    best = min(res["models"], key=lambda k: res["models"][k]["lopo_pooled_mae900"])
    bm = res["models"][best]
    res["selected"] = best
    res["verdict"] = "VALIDATED" if bm["lopo_pooled_mae900"] <= TOL and bm["pairs_within_tol"] >= 8 else "NOT_VALIDATED"
    cols = models[best]
    # time holdout vs M0 (flat per pair)
    days = sorted(r.time.dt.normalize().unique())
    cut = days[len(days) - int(np.ceil(0.25 * len(days)))]
    fr, ho = r[r.time < cut], r[(r.time >= cut) & (r.stake == REF)]
    m_t = fit_all(fr, cols)
    m0 = fr[fr.stake == REF].groupby(["sym", "side"]).cost.median()
    e_sel = np.abs(predict(ho, cols, m_t) - ho.cost)
    e_m0 = np.abs(np.array([m0[(s, d)] for s, d in zip(ho.sym, ho.side)]) - ho.cost)
    res["time_holdout_mae900"] = {"selected": round(float(np.median(e_sel)), 3), "M0_flat": round(float(np.median(e_m0)), 3)}
    m = fit_all(r, cols)
    res["final"] = {"hs_coef": [round(float(c), 4) for c in m[0]], "impact_lnk_gamma": [round(x, 4) for x in m[1]]}
    # restatement
    t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather").sort_values("open_date").reset_index(drop=True)
    t["sym"] = t.pair.str.replace("/", "")
    od, cd = pd.to_datetime(t.open_date, utc=True), pd.to_datetime(t.close_date, utc=True)
    ei, eo = lookup(est, t.sym, od), lookup(est, t.sym, cd)
    res["inputs_filled_with_pooled_median"] = int(ei[list(cols)].isna().any(axis=1).sum() + eo[list(cols)].isna().any(axis=1).sum())
    med = r[list(cols)].median()
    ei, eo = ei.fillna(med), eo.fillna(med)
    st = t.stake_amount.to_numpy(float)

    def rt(scale):
        a = ei.assign(stake=st * scale)
        b = eo.assign(stake=st * scale)
        return np.nan_to_num(predict(a, cols, m), nan=0.0), np.nan_to_num(predict(b, cols, m), nan=0.0)

    one = np.ones(len(t))
    cin, cout = rt(one)
    sc = t.scale_pp_per_abs.to_numpy(float)
    gross = t.profit_abs.to_numpy(float) * sc
    cost1 = st * (cin + cout) / 1e4 * sc
    res["missing_inputs"] = int(ei.isna().any(axis=1).sum() + eo.isna().any(axis=1).sum())
    res["eras"] = {e: {"n": int(k.sum()), "gross_pp": round(float(gross[k].sum()), 2), "cost_pp": round(float(cost1[k].sum()), 2),
                       "net_pp": round(float((gross - cost1)[k].sum()), 2), "median_rt_bps": round(float(np.median((cin + cout)[k])), 1)}
                   for e in ("E0", "early", "late") for k in [(t.era == e).to_numpy()]}
    tg, tn = float(gross.sum()), float((gross - cost1).sum())
    res["total"] = {"gross_pp": round(tg, 2), "net_pp": round(tn, 2), "gross_pct_yr": round(tg / YEARS, 2), "net_pct_yr": round(tn / YEARS, 2)}
    res["median_rt_bps_by_year"] = pd.Series(cin + cout).groupby(od.dt.year.to_numpy()).median().round(1).to_dict()
    res["median_rt_bps_by_pair"] = pd.Series(cin + cout).groupby(t.sym.to_numpy()).median().round(1).to_dict()
    hist = t[t.era.isin(Z.ERAS)].reset_index()
    _, mk = Z.masks(hist, pd.read_feather(C.RESULTS / "hist_depth.feather"))
    g = np.zeros(len(t), bool)
    g[hist["index"].to_numpy()] = mk["a_fixed"]
    s2 = np.where(g, 2.0, 1.0)
    c2i, c2o = rt(s2)
    cost2 = s2 * st * (c2i + c2o) / 1e4 * sc
    extra = gross * g - (cost2 - cost1)
    net1 = gross - cost1
    res["sizer_a_net"] = {e: {"delta_net_pp": round(float(extra[k].sum()), 2),
                              "excess_net_pp": round(float(extra[k].sum() - g[k].mean() * net1[k].sum()), 2)}
                          for e in Z.ERAS for k in [(t.era == e).to_numpy()]}
    C.write_json(C.RESULTS / ("cost_ohlc_amend2.json" if amend2 else "cost_ohlc_amend1.json" if amend else "cost_ohlc.json"), res)
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
