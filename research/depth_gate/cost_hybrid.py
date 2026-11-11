"""053 part 3c: anchored hybrid historical cost (preregistration_cost_hybrid.json).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.cost_hybrid

cost = M0(pair, side, stake) * clip((A_t / A_ref) ^ e, 0.25, 4); -> results/cost_hybrid.json.
`hybrid_cost_fn(variant)` is what later restatements (054 arms) call.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.depth_gate import common as C
from research.depth_gate import cost as M
from research.depth_gate import cost_ohlc as Q
from research.depth_gate import sizer as Z

VARIANTS = {"N": ("n", -0.4983), "V": ("qv", -0.3908), "flat": (None, 0.0)}
CLIP = (0.25, 4.0)


def m0(r: pd.DataFrame) -> dict:
    r = r.copy()
    r["N"] = M.attach_n(r, M.um_bars())
    return M.fit(r)


def m0_cost(m, sym, side, stake):
    g = np.array(M.GRID, float)
    iv = np.array([m["I"].get((sym, side, s), np.nan) for s in M.GRID])
    ok = np.isfinite(iv)
    return m["H"][sym] + np.interp(stake, g[ok], iv[ok])


def refs(r: pd.DataFrame, est: dict, col: str, before=None) -> dict:
    s = r.drop_duplicates(["sym", "time"])
    if before is not None:
        s = s[s.time < before]
    x = Q.lookup(est, s.sym, s.time)[col].to_numpy(float)
    return pd.Series(x).groupby(s.sym.to_numpy()).median().to_dict()


def mult(a, ref, e):
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(np.isfinite(a) & (a > 0), (np.asarray(a, float) / ref) ** e, 1.0)
    return np.clip(x, *CLIP)


def main() -> int:
    r = pd.read_feather(C.RESULTS / "cost_live_rows.feather")
    m = m0(r)
    est = Q.est_table()
    days = sorted(r.time.dt.normalize().unique())
    cut = days[len(days) - int(np.ceil(0.25 * len(days)))]
    ho = r[(r.time >= cut) & (r.stake == M.REF)].reset_index(drop=True)
    base = np.array([m0_cost(m, s, d, M.REF) for s, d in zip(ho.sym, ho.side)])
    out = {"m0_fit_days": m["fit_days"], "holdout_mae900": {}, "restatement": {}}
    A_ho = Q.lookup(est, ho.sym, ho.time)
    for v, (col, e) in VARIANTS.items():
        if col is None:
            out["holdout_mae900"][v] = round(float(np.median(np.abs(base - ho.cost))), 3)
            continue
        rf = refs(r, est, col, before=cut)
        p = base * mult(A_ho[col].to_numpy(float), np.array([rf[s] for s in ho.sym]), e)
        out["holdout_mae900"][v] = round(float(np.median(np.abs(p - ho.cost))), 3)
    t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather").sort_values("open_date").reset_index(drop=True)
    t["sym"] = t.pair.str.replace("/", "")
    od, cd = pd.to_datetime(t.open_date, utc=True), pd.to_datetime(t.close_date, utc=True)
    ei, eo = Q.lookup(est, t.sym, od), Q.lookup(est, t.sym, cd)
    st = t.stake_amount.to_numpy(float)
    sc = t.scale_pp_per_abs.to_numpy(float)
    gross = t.profit_abs.to_numpy(float) * sc
    hist = t[t.era.isin(Z.ERAS)].reset_index()
    _, mk = Z.masks(hist, pd.read_feather(C.RESULTS / "hist_depth.feather"))
    g = np.zeros(len(t), bool)
    g[hist["index"].to_numpy()] = mk["a_fixed"]
    for v, (col, e) in VARIANTS.items():
        rf = refs(r, est, col) if col else {}

        def rt(scale):
            ci = np.array([m0_cost(m, s, "buy", k * x) for s, x, k in zip(t.sym, st, scale)])
            co = np.array([m0_cost(m, s, "sell", k * x) for s, x, k in zip(t.sym, st, scale)])
            if col:
                ref = np.array([rf[s] for s in t.sym])
                mi, mo = mult(ei[col].to_numpy(float), ref, e), mult(eo[col].to_numpy(float), ref, e)
                return ci * mi, co * mo, mi
            return ci, co, np.ones(len(t))

        ci, co, mi = rt(np.ones(len(t)))
        cost1 = st * (ci + co) / 1e4 * sc
        net1 = gross - cost1
        res = {e_: {"gross_pp": round(float(gross[k].sum()), 2), "cost_pp": round(float(cost1[k].sum()), 2),
                    "net_pp": round(float(net1[k].sum()), 2), "median_rt_bps": round(float(np.median((ci + co)[k])), 1)}
               for e_ in ("E0", "early", "late") for k in [(t.era == e_).to_numpy()]}
        res["total"] = {"net_pp": round(float(net1.sum()), 2), "net_pct_yr": round(float(net1.sum()) / M.YEARS, 2)}
        res["median_rt_bps_by_year"] = pd.Series(ci + co).groupby(od.dt.year.to_numpy()).median().round(1).to_dict()
        res["median_rt_bps_by_pair_year"] = {
            s_: pd.Series((ci + co)[(t.sym == s_).to_numpy()]).groupby(od.dt.year.to_numpy()[(t.sym == s_).to_numpy()]).median().round(1).to_dict()
            for s_ in sorted(t.sym.unique())}
        res["clip_rate"] = round(float(((mi <= CLIP[0]) | (mi >= CLIP[1])).mean()), 3)
        s2 = np.where(g, 2.0, 1.0)
        c2i, c2o, _ = rt(s2)
        cost2 = s2 * st * (c2i + c2o) / 1e4 * sc
        extra = gross * g - (cost2 - cost1)
        res["sizer_a_net_excess"] = {e_: round(float(extra[k].sum() - g[k].mean() * net1[k].sum()), 2)
                                     for e_ in Z.ERAS for k in [(t.era == e_).to_numpy()]}
        out["restatement"][v] = res
    C.write_json(C.RESULTS / "cost_hybrid.json", out)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
