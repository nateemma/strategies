"""098 cost levers (research/cost_levers/preregistration.json): Kraken capacity curve of HE2+S25+MX / MXVS, and the
binance.us books at the announced 2027 fees. Re-prices recorded trades; no backtest.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.cost_levers.cl volume|check|run
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.exit_bound import xb
from research.kraken_hold import hold as HO
from research.kraken_mx import mx
from research.live_pnl.depth import walk_cost_bps
from research.venue_kraken.tiers import BT_FEE, SPREAD, YEARS
from research.vol_sizer import vs

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = mx.ROOT / "user_data" / "data"
FEES = json.loads((HERE / "fees_20261224.json").read_text())
WALLETS = (10000, 25000, 50000, 100000, 200000)
BOOKS = {"MX": None, "MXVS": "VS"}
ERAS = ("early", "late")
GRID = np.geomspace(5, 1_000_000, 80)
HEADROOM = 10.0


def _save(name: str, d: dict) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(d, indent=1) + "\n")


def volume() -> int:
    """today's 24 h quote volume per pair, averaged over the depth days; only volumes are kept (public API)"""
    import time

    import ccxt

    ex, out = ccxt.kraken({"enableRateLimit": True}), {}
    for p in json.loads((HERE.parents[0] / "live_pnl/depth_recorder_pairs_kraken_book.json").read_text()):
        r = ex.publicGetOHLC({"pair": ex.market_id(p) if ex.markets else ex.load_markets() and ex.market_id(p), "interval": 15})
        rows = next(v for k, v in r["result"].items() if k != "last")
        qv = pd.Series([float(x[5]) * float(x[6]) for x in rows], index=pd.to_datetime([int(x[0]) for x in rows], unit="s", utc=True))
        out[p.split("/")[0]] = round(96 * float(qv[qv.index >= "2026-12-22"].iloc[:-1].mean()))
        time.sleep(1)
    _save("volume_now.json", {"window": "2026-12-22 to 2026-12-24", "qv24_usd": out})
    print(out)
    return 0


def _curves(run: str, since: str, pairs=None) -> dict:
    """pair -> {side: array snapshots x GRID of one-way cost in bp}, plus the share beyond the recorded levels"""
    rows: dict = {}
    for f in sorted((DATA / "depth_recorder" / run).glob("depth-*.jsonl.gz")):
        if f.name[6:16] < since:
            continue
        try:
            with gzip.open(f, "rt") as fh:
                for line in fh:
                    r = json.loads(line)
                    p = r["pair"].split("/")[0]
                    if r.get("depth_missing") or (pairs and p not in pairs):
                        continue
                    for side, lv in (("buy", r["asks"]), ("sell", r["bids"])):
                        c = [walk_cost_bps(lv, float(r["mid"]), s, side) for s in GRID]
                        rows.setdefault(p, {}).setdefault(side, []).append(c)
        except EOFError:                      # today's file is still being written
            pass
    return {p: {k: np.array(v, float) for k, v in d.items()} for p, d in rows.items()}


def _cost(cur: dict, q: float) -> dict:
    return {p: {s: np.quantile(a[:, :, 0], q, axis=0) for s, a in d.items()} for p, d in cur.items()}


def _qv(pair: str) -> pd.Series:
    d = pd.read_feather(DATA / "kraken_priced" / f"{pair}_USDT-15m.feather", columns=["date", "close", "volume"])
    return pd.Series((d.close * d.volume).to_numpy(float), index=pd.to_datetime(d.date, utc=True))


def _bear(cls: str, s: int) -> pd.DataFrame:
    rows = []
    for f in mx.GC.ALL:
        p = HO.SIDECAR / (f"{cls}_{f}" + ("" if s == 1 else "_s2") + "_bs.jsonl")
        rows += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows)
    d["open_date"] = pd.to_datetime(d.time, utc=True)
    d["b"] = d.out / d["in"]
    return d.drop_duplicates(["pair", "open_date"], keep="last")[["pair", "open_date", "b"]]


def book(name: str, s: int) -> pd.DataFrame:
    with vs.use(BOOKS[name]):
        w = xb._net(mx.BOOK["wf"].format(s=s))
        w = w.merge(_bear(mx.CLS["wf"], s), on=["pair", "open_date"], how="left")
    w["sym"] = w.pair.str.split("/").str[0]
    for c in ("qv_sig", "qv_in", "qv_out", "qv24"):
        w[c] = np.nan
    for p, i in w.groupby("sym").groups.items():
        q = _qv(p)
        o, c = w.loc[i, "open_date"].dt.floor("15min"), w.loc[i, "close_date"].dt.floor("15min")
        w.loc[i, "qv_sig"] = q.reindex(o - pd.Timedelta(minutes=15)).to_numpy()
        w.loc[i, "qv_in"], w.loc[i, "qv_out"] = q.reindex(o).to_numpy(), q.reindex(c).to_numpy()
        w.loc[i, "qv24"] = q.rolling(96).sum().reindex(o - pd.Timedelta(minutes=15)).to_numpy()
    w["cap"] = w.b * w.qv_sig / HEADROOM
    return w


def _tier(vol: float, assets: float | None) -> tuple:
    r = [t for t in FEES["kraken"]["tiers"] if vol >= t["min_usd"] or (assets and t["min_assets"] and assets >= t["min_assets"])][-1]
    return r["maker"] / 100, r["taker"] / 100


def _prev_month(t: pd.DataFrame, stake: pd.Series) -> pd.Series:
    """the previous calendar month's traded volume per trade (first month: its own), as research/venue_kraken/tiers.py"""
    v = (2 * stake).groupby(t.month).sum()
    v = v.reindex(pd.period_range(v.index.min(), v.index.max(), freq="M"), fill_value=0.0)
    pv = v.shift(1)
    pv.iloc[0] = v.iloc[0]
    return t.month.map(pv).astype(float)


def price(w: pd.DataFrame, W: float, layer: int, cost: dict | None = None, now: dict | None = None, assets: bool = True) -> pd.DataFrame:
    k = W / 10000
    capped = w.stake >= 0.98 * w.cap
    st = w.stake * k if layer == 1 else pd.Series(np.where(capped, w.stake, np.minimum(k * w.stake, w.cap)), index=w.index)
    f = [_tier(v, W if assets else None) for v in _prev_month(w, st)]
    mk, tk = (np.array([x[j] for x in f]) for j in (0, 1))
    em, xm = w.entry_first_bar.to_numpy(bool), w.exit_maker.to_numpy(bool)
    if layer >= 4:
        em, xm = em & (st <= w.qv_in / 10).to_numpy(), xm & (st <= w.qv_out / 10).to_numpy()
    if layer >= 3:
        eff = st.to_numpy() * w.sym.map(now).to_numpy(float) / w.qv24.to_numpy()
        one = {sd: np.array([np.interp(np.log(e), np.log(GRID), cost[p][sd]) for e, p in zip(eff, w.sym)]) / 1e4 for sd in ("buy", "sell")}
    else:
        one = {"buy": SPREAD, "sell": SPREAD}
    c = np.where(em, mk, tk + one["buy"]) + np.where(xm, mk, tk + one["sell"]) - 2 * BT_FEE
    return pd.DataFrame({"era": w.era, "stake": st, "net": w.profit_abs * st / w.stake - st * c, "em": em, "xm": xm,
                         "bp": 1e4 * (c + 2 * BT_FEE)})


def _pct(x: pd.DataFrame, W: float) -> dict:
    return {e: round(100 * float(x.net[x.era == e].sum()) / W / YEARS[e], 2) for e in ERAS}


def check() -> int:
    r, ok = {}, True
    for b in BOOKS:
        for s in (1, 2):
            w = book(b, s)
            d = {"trades": len(w), "no_log_or_bar": int(w[["b", "qv_sig", "qv_in", "qv_out", "qv24"]].isna().any(axis=1).sum()),
                 "within_cap": round(float((w.stake <= 1.01 * w.cap).mean()), 4), "at_cap": round(float((w.stake >= 0.98 * w.cap).mean()), 3),
                 "bear": round(float((w.b < 0.999).mean()), 3),
                 "net_max_abs_diff": float((price(w, 10000, 1, assets=False).net - w.net).abs().max())}
            d["pass"] = d["no_log_or_bar"] == 0 and d["within_cap"] >= 0.99 and d["net_max_abs_diff"] < 1e-6
            ok &= d["pass"]
            r[f"{b}_s{s}"] = d
            print(b, s, d)
    few, month = _curves("kraken2", "2026-12-21"), _curves("kraken1", "2026-11-22", {"SOL", "XRP"})
    i = int(np.argmin(abs(GRID - 1000)))
    a, m = _cost(few, .5), _cost(month, .5)
    r["depth"] = {p: {sd: [round(float(a[p][sd][i]), 2), round(float(m[p][sd][i]), 2)] for sd in ("buy", "sell")} for p in m}
    good = all(0.5 <= x / y <= 2 for d in r["depth"].values() for x, y in d.values())
    r["snapshots"] = {p: len(d["buy"]) for p, d in few.items()}
    r["pass"] = bool(ok and good and len(r["depth"]) == 2 and len(few) == 10)
    print("depth at ~1,000 USD, bp one way [few days, month]", r["depth"], "\nsnapshots", r["snapshots"], "\ninstrument", "PASS" if r["pass"] else "FAIL")
    _save("instrument.json", r)
    return 0 if r["pass"] else 1


def _trades2(rid: str) -> pd.DataFrame:
    """a seed-2 binance.us book (arm records with an _s2 suffix, as research/cash_hurdle/cash.py)"""
    from evaluation.pool import pool

    plan = json.loads((mx.STRAT / "evaluation" / "folds" / f"plan_{rid}.json").read_text())
    for f in plan["folds"]:
        f["arm_tag"] += "_s2"
    p = pool(plan)
    assert not p["folds_missing"], (rid, p["folds_missing"])
    t = pd.DataFrame(p["trades"])
    t["era"] = np.where(t.fold_id.isin([f"f{i:02d}" for i in range(8)]), "early", "late")
    return t


def _bus() -> dict:
    from research.wfilter.judge import trades

    F27 = FEES["binanceus_2027"]["tiers"]
    out = {}
    for rid, sd, W in (("cs_aro", 1, 10000), ("cs_aro_r2", 2, 10000), ("cs_aro_all3k", 1, 10000), ("cs_aro_all3k_r2", 2, 10000),
                       ("w_free_b150w", 1, 2500)):
        t = _trades2(rid) if sd == 2 else trades(rid)
        st = t.stake_amount.astype(float)
        t["month"] = pd.to_datetime(t.open_date, utc=True).dt.tz_localize(None).dt.to_period("M")
        pa = t.profit_abs.astype(float)
        cat = np.where(t.pair.str.split("/").str[0].isin(["ETH", "SOL", "BNB", "XRP"]), "cat2", "cat3")
        f27 = np.array([[x for x in F27 if v >= x["min_usd"]][-1][c]["taker"] / 100 for v, c in zip(_prev_month(t, st), cat)])
        r = {"trades": len(t), "wallet": W}
        for n, f in (("recorded_0.10", np.full(len(t), .001)), ("promotion_0.02", np.full(len(t), .0002)), ("from_2027-01-15", f27)):
            net = pa - st * 2 * (f - .001)
            r[n] = {e: round(100 * float(net[t.era == e].sum()) / W / YEARS[e], 2) for e in ERAS}
        r["mean_taker_fee_2027_pct"] = {e: round(100 * float((f27 * st)[t.era == e].sum() / st[t.era == e].sum()), 3) for e in ERAS}
        out[rid] = r
        print(rid, r)
    return out


def run() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed")
        return 1
    from research.cash_hurdle.cash import add_floor

    cur = _curves("kraken2", "2026-12-21")
    now = json.loads((OUT / "volume_now.json").read_text())["qv24_usd"]
    med, p90 = _cost(cur, .5), _cost(cur, .9)
    res: dict = {"books": {}, "seed_mean": {}, "reading": {}}
    for b in BOOKS:
        ws = {s: book(b, s) for s in (1, 2)}
        for W in WALLETS:
            for s, w in ws.items():
                r = {"L1_by_volume_only": _pct(price(w, W, 1, assets=False), W)}
                x = {n: price(w, W, l, c, now) for n, l, c in (("L1", 1, None), ("L2", 2, None), ("L3", 3, med), ("L4", 4, med), ("L4_stress", 4, p90))}
                r |= {n: _pct(v, W) for n, v in x.items()}
                y = x["L4"]
                r["stake_vs_full_scaling"] = {e: round(float(y.stake[y.era == e].sum() / (w.stake[w.era == e].sum() * W / 10000)), 3) for e in ERAS}
                r["round_trip_bp"] = {e: round(float((y.bp * y.stake)[y.era == e].sum() / y.stake[y.era == e].sum()), 1) for e in ERAS}
                r["maker_legs_kept"] = round(float((y.em.sum() + y.xm.sum()) / (w.entry_first_bar.sum() + w.exit_maker.sum())), 3)
                res["books"].setdefault(b, {}).setdefault(str(W), {})[f"s{s}"] = r
            q = res["books"][b][str(W)]
            m = {n: {e: round((q["s1"][n][e] + q["s2"][n][e]) / 2, 2) for e in ERAS} for n in ("L1_by_volume_only", "L1", "L2", "L3", "L4", "L4_stress")}
            res["seed_mean"].setdefault(b, {})[str(W)] = m
            base = res["books"][b]["10000"]
            res["reading"].setdefault(b, {})[str(W)] = {
                "scales": "base" if W == 10000 else "SCALES" if all(q[f"s{s}"]["L4"][e] >= base[f"s{s}"]["L4"][e] for s in (1, 2) for e in ERAS) else "DOES_NOT_SCALE",
                "floor_met_L4": add_floor(m["L4"])["met"], "stake": q["s1"]["stake_vs_full_scaling"], "bp": q["s1"]["round_trip_bp"], "maker_kept": q["s1"]["maker_legs_kept"]}
            print(b, W, m, res["reading"][b][str(W)])
    res["binanceus_fees_only_upper_bound"] = _bus()
    _save("result.json", res)
    return 0


if __name__ == "__main__":
    sys.exit({"volume": volume, "check": check, "run": run}[sys.argv[1]]())
