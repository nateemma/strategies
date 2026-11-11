"""053 part 3: historical execution cost for w_free from UM depth scaled to binance.us (preregistration_cost.json).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.cost

-> results/cost.json (+ results/um_bars.feather cache, results/cost_live_rows.feather).
Deviation (declared in README): the live walk grid adds 1500 / 2500 USDT so the sizer's doubled stakes (<= 1800)
interpolate inside the grid.
"""
from __future__ import annotations

import gzip
import json
import sys

import numpy as np
import pandas as pd

from research.depth_gate import common as C
from research.depth_gate import features as F
from research.depth_gate import sizer as Z
from research.live_pnl import depth as D

GRID = (100, 200, 300, 500, 900, 1500, 2500)
REF, TOL_BPS = 900, 5.0
OV_FIRST, OV_LAST = "2026-10-16", "2026-11-09"
YEARS = 3.68
ALTS = [s for s in C.SYMS if s != "BTCUSDT"]


def um_bars() -> pd.DataFrame:
    p = C.RESULTS / "um_bars.feather"
    if p.is_file():
        return pd.read_feather(p)
    grid = pd.date_range(f"{C.FIRST_DAY}", f"{C.EXT_LAST} 23:45", freq="15min", tz="UTC")
    out = pd.DataFrame(index=grid.as_unit("ns"))
    for sym in ALTS:
        b = F.to_bars(F.snapshots_hist(sym), grid)
        out[f"{sym}_bid"], out[f"{sym}_ask"] = b["bid"].to_numpy(), b["ask"].to_numpy()
        print(sym, round(float(b["bid"].notna().mean()), 3), flush=True)
    out = out.reset_index(names="date")
    out.to_feather(p)
    return out


def live_rows() -> pd.DataFrame:
    rows = []
    for f in sorted(C.LIVE.glob("depth-*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("trigger") != "schedule" or d.get("depth_missing") or not d.get("bids") or not d.get("asks"):
                    continue
                b, a = d["bids"], d["asks"]
                mid = float(d.get("mid") or (b[0][0] + a[0][0]) / 2)
                hs = (a[0][0] - b[0][0]) / 2 / mid * 1e4
                for side, lv in (("buy", a), ("sell", b)):
                    for s in GRID:
                        c, ext = D.walk_cost_bps(lv, mid, s, side)
                        if not ext:
                            rows.append((d["pair"].replace("/", ""), d["time"], side, s, c, hs))
    r = pd.DataFrame(rows, columns=["sym", "time", "side", "stake", "cost", "hs"])
    r["time"] = pd.to_datetime(r["time"], utc=True)
    return r[(r.time >= pd.Timestamp(OV_FIRST, tz="UTC")) & (r.time < pd.Timestamp(OV_LAST, tz="UTC") + pd.Timedelta(days=1))].reset_index(drop=True)


def attach_n(r: pd.DataFrame, ub: pd.DataFrame) -> np.ndarray:
    u = ub.set_index(pd.DatetimeIndex(pd.to_datetime(ub["date"], utc=True)).as_unit("ns"))
    T = pd.DatetimeIndex(r["time"]).as_unit("ns")
    out = np.full(len(r), np.nan)
    for (sym, side), idx in r.groupby(["sym", "side"]).indices.items():
        col = f"{sym}_{'ask' if side == 'buy' else 'bid'}"
        if col in u:
            out[idx] = u[col].reindex(T[idx]).to_numpy(float)
    return out


def fit(r: pd.DataFrame) -> dict:
    days = sorted(r.time.dt.normalize().unique())
    cut = days[len(days) - int(np.ceil(0.25 * len(days)))]
    fr, ho = r[r.time < cut], r[r.time >= cut]
    H = fr.groupby("sym")["hs"].median().to_dict()
    I = (fr.assign(imp=fr.cost - fr.hs).groupby(["sym", "side", "stake"])["imp"].median()).to_dict()
    Nmed = fr.drop_duplicates(["sym", "side", "time"]).groupby(["sym", "side"])["N"].median().to_dict()
    f9 = fr[(fr.stake == REF) & np.isfinite(fr.N)].copy()
    f9["imp"] = f9.cost - f9.hs
    f9["I0"] = [I[(s, d, REF)] for s, d in zip(f9.sym, f9.side)]
    f9 = f9[(f9.imp > 0) & (f9.I0 > 0)]
    y = np.log(f9.imp / f9.I0)
    x = -np.log(f9.N / [Nmed[(s, d)] for s, d in zip(f9.sym, f9.side)])
    beta = float((x * y).sum() / (x * x).sum())
    m = {"H": H, "I": I, "Nmed": Nmed, "beta": beta, "fit_days": [str(days[0].date()), str(cut.date())],
         "n_days": len(days)}

    def pred(df, b):
        mult = (df.N / [m["Nmed"][(s, d)] for s, d in zip(df.sym, df.side)]) ** (-b)
        mult = np.where(np.isfinite(mult), mult, 1.0)
        return np.array([m["H"][s] for s in df.sym]) + np.array(
            [m["I"][(s, d, st)] for s, d, st in zip(df.sym, df.side, df.stake)]) * mult

    h9 = ho[ho.stake == REF]
    err_b, err_0 = np.abs(pred(h9, beta) - h9.cost), np.abs(pred(h9, 0.0) - h9.cost)
    m["holdout_mae900"] = {"beta": round(float(np.median(err_b)), 3), "beta0": round(float(np.median(err_0)), 3)}
    m["use_beta"] = bool(np.median(err_b) < np.median(err_0))
    use = beta if m["use_beta"] else 0.0
    e = pd.Series(np.abs(pred(h9, use) - h9.cost)).groupby(h9.sym.to_numpy()).median()
    m["pair_mae900"] = e.round(2).to_dict()
    m["flagged"] = sorted(e[e > TOL_BPS].index)
    m["cost900_median"] = h9.groupby("sym")["cost"].median().round(1).to_dict()
    return m


def cost_fn(m: dict, ubi: pd.DataFrame):
    b = m["beta"] if m["use_beta"] else 0.0

    def f(sym, stake, ts, side):
        g = np.array(GRID, float)
        iv = np.array([m["I"].get((sym, side, s), np.nan) for s in GRID])
        imp = float(np.interp(stake, g[np.isfinite(iv)], iv[np.isfinite(iv)]))
        mult = 1.0
        col = f"{sym}_{'ask' if side == 'buy' else 'bid'}"
        if b and col in ubi and ts in ubi.index:
            n = ubi.at[ts, col]
            if np.isfinite(n) and n > 0:
                mult = (n / m["Nmed"][(sym, side)]) ** (-b)
        return m["H"][sym] + imp * mult
    return f


def restate(m: dict, ub: pd.DataFrame) -> dict:
    ubi = ub.set_index(pd.DatetimeIndex(pd.to_datetime(ub["date"], utc=True)))
    f = cost_fn(m, ubi)
    t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather")
    t = t.sort_values("open_date").reset_index(drop=True)
    t["sym"] = t.pair.str.replace("/", "")
    od, cd = pd.to_datetime(t.open_date, utc=True), pd.to_datetime(t.close_date, utc=True)

    def c_of(scale):
        cin = np.array([f(s, k * st, o, "buy") for s, st, o, k in zip(t.sym, t.stake_amount, od, scale)])
        cout = np.array([f(s, k * st, c, "sell") for s, st, c, k in zip(t.sym, t.stake_amount, cd, scale)])
        return scale * t.stake_amount.to_numpy(float) * (cin + cout) / 1e4, cin, cout

    one = np.ones(len(t))
    cost1, cin, cout = c_of(one)
    sc = t.scale_pp_per_abs.to_numpy(float)
    gross = t.profit_abs.to_numpy(float) * sc
    out = {"model": {k: v for k, v in m.items() if k not in ("I", "Nmed")}, "eras": {}}
    flag = t.sym.isin(m["flagged"]).to_numpy()
    for e in ("E0", "early", "late"):
        k = (t.era == e).to_numpy()
        out["eras"][e] = {"n": int(k.sum()), "gross_pp": round(float(gross[k].sum()), 2),
                          "cost_pp": round(float((cost1 * sc)[k].sum()), 2),
                          "net_pp": round(float((gross - cost1 * sc)[k].sum()), 2),
                          "net_pp_unflagged": round(float((gross - cost1 * sc)[k & ~flag].sum()), 2),
                          "median_rt_bps": round(float(np.median((cin + cout)[k])), 1)}
    tot_g, tot_n = float(gross.sum()), float((gross - cost1 * sc).sum())
    out["total"] = {"gross_pp": round(tot_g, 2), "net_pp": round(tot_n, 2),
                    "gross_pct_yr": round(tot_g / YEARS, 2), "net_pct_yr": round(tot_n / YEARS, 2)}
    out["by_pair_median_rt_bps"] = pd.Series(cin + cout).groupby(t.sym.to_numpy()).median().round(1).to_dict()
    # amendment-1 sizer (cut a) with the cost of its doubled stake
    hist = t[t.era.isin(Z.ERAS)].reset_index()
    _, mk = Z.masks(hist, pd.read_feather(C.RESULTS / "hist_depth.feather"))
    g = np.zeros(len(t), bool)
    g[hist["index"].to_numpy()] = mk["a_fixed"]
    cost2, _, _ = c_of(np.where(g, 2.0, 1.0))
    extra = gross * g - (cost2 - cost1) * sc            # net gain of the doubling, per trade
    out["sizer_a_net"] = {}
    for e in Z.ERAS:
        k = (t.era == e).to_numpy()
        share = float(g[k].mean())
        net1 = gross - cost1 * sc
        out["sizer_a_net"][e] = {"fires": int(g[k].sum()), "delta_net_pp": round(float(extra[k].sum()), 2),
                                 "excess_net_pp": round(float(extra[k].sum() - share * net1[k].sum()), 2),
                                 "extra_cost_pp": round(float(((cost2 - cost1) * sc)[k].sum()), 2)}
    return out


def main() -> int:
    ub = um_bars()
    r = live_rows()
    r["N"] = attach_n(r, ub)
    r.to_feather(C.RESULTS / "cost_live_rows.feather")
    m = fit(r)
    res = restate(m, ub)
    C.write_json(C.RESULTS / "cost.json", res)
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
