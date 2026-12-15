"""Kraken maker fill calibration, Part 1 (research/kraken_maker/preregistration_part1.json). No P&L.

Resting limit buys at the f15 entries and resting take-profit sells, judged from Kraken trade prints
(strict / Qmed / touch), against the candle rule (bar low through the limit by c bp).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.kraken_maker.fills check|calibrate
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE.parents[2] / "data"
PRINTS = DATA / "external" / "kraken" / "trades"
BARS = DATA / "kraken_f15"
DEPTH = DATA / "depth_recorder" / "kraken1"
BOOKS_E = ("g03_s1", "g03_s2", "g02_s1", "g02_s2")
BOOKS_X = ("g03_s1", "g03_s2")
KS, WS, CS = (0, 5, 10), (10, 15, 30, 60), (0, 1, 2, 5, 10)
TP = 0.022
DEPTH_SYMS = ("BTC", "ETH", "SOL", "XRP")
Q_FROM, Q_TO = pd.Timestamp("2026-11-22", tz="UTC"), pd.Timestamp("2026-12-15", tz="UTC")
M15 = pd.Timedelta(minutes=15)


def _sym(pair: str) -> str:
    return pair.split("/")[0]


@lru_cache(maxsize=None)
def prints(sym: str):
    d = pd.read_parquet(PRINTS / f"{sym}USD.parquet", columns=["id", "ts", "price", "amount"]).sort_values("id")
    return d.ts.to_numpy(np.int64), d.price.to_numpy(float), d.amount.to_numpy(float)


@lru_cache(maxsize=None)
def bars(sym: str) -> pd.DataFrame:
    d = pd.read_feather(BARS / f"{sym}_USDT-15m.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.set_index("date")


@lru_cache(maxsize=None)
def tick(sym: str) -> float:
    p = np.unique(prints(sym)[1][-200_000:])
    g = np.diff(p)
    return 10.0 ** round(math.log10(g[g > 0].min()))


def _ms(t: pd.Timestamp) -> int:
    return int(t.value // 1_000_000)


def units() -> tuple[pd.DataFrame, pd.DataFrame]:
    from research.forward_f15 import f15

    e = pd.concat([f15.trades(b).assign(book=b) for b in BOOKS_E])
    e["open_date"] = pd.to_datetime(e.open_date, utc=True)
    ent = e.groupby(["pair", "open_date"], as_index=False).agg(size=("stake_amount", "max"), books=("book", "nunique"))
    x = e[e.book.isin(BOOKS_X)].copy()
    x["close_date"] = pd.to_datetime(x.close_date, utc=True)
    tp = x.groupby(["pair", "open_date", "close_date"], as_index=False).agg(
        size=("stake_amount", "max"), exit_reason=("exit_reason", "first"))
    tp["size"] *= 1 + TP
    return ent, tp


def _bar_usd(sym: str) -> float:
    """median 15-min USD print volume over the depth dates"""
    t, p, a = prints(sym)
    m = (t >= _ms(Q_FROM)) & (t < _ms(Q_TO))
    s = pd.Series(p[m] * a[m], index=pd.to_datetime(t[m], unit="ms", utc=True))
    return float(s.resample("15min").sum().loc[lambda v: v > 0].median())


def queues() -> dict:
    snaps = {s: {"bid": [], "ask": []} for s in DEPTH_SYMS}
    for f in sorted(DEPTH.glob("depth-*.jsonl.gz")):
        if not (Q_FROM <= pd.Timestamp(f.name[6:16], tz="UTC") < Q_TO):
            continue
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                s = r["pair"].split("/")[0]
                if s in snaps and r.get("bids") and r.get("asks"):
                    snaps[s]["bid"].append(r["bids"][0][0] * r["bids"][0][1])
                    snaps[s]["ask"].append(r["asks"][0][0] * r["asks"][0][1])
    syms = sorted({_sym(p) for p in units()[0].pair})
    vol = {s: _bar_usd(s) for s in sorted(set(syms) | set(DEPTH_SYMS))}
    meas = {s: {side: float(np.median(v)) for side, v in d.items()} | {"n": len(d["bid"])} for s, d in snaps.items()}
    r = {side: float(np.median([meas[s][side] / vol[s] for s in DEPTH_SYMS])) for side in ("bid", "ask")}
    q = {s: ({"bid": meas[s]["bid"], "ask": meas[s]["ask"], "from": "snapshots"} if s in meas else
             {"bid": r["bid"] * vol[s], "ask": r["ask"] * vol[s], "from": "r x bar volume"}) for s in syms}
    return {"r": r, "measured": meas, "bar_usd_median": vol, "Q": q}


def _fill(t, p, a, t0, t1, price, need, buy: bool) -> dict:
    """print-truth fills of a resting order at `price` over [t0, t1)"""
    i0, i1 = np.searchsorted(t, t0, "left"), np.searchsorted(t, t1, "left")
    tt, pp, aa = t[i0:i1], p[i0:i1], a[i0:i1]
    eps = abs(price) * 1e-9
    through = pp < price - eps if buy else pp > price + eps
    at = np.abs(pp - price) <= eps
    cum = np.cumsum(np.where(at, pp * aa, 0.0))
    q = through | (cum >= need)
    j = int(np.argmax(q)) if q.any() else -1
    return {"strict": bool(through.any()), "touch": bool((through | at).any()), "qmed": j >= 0,
            "qmed_min": (tt[j] - t0) / 60_000 if j >= 0 else None, "n_prints": int(i1 - i0)}


def entry_rows(ent: pd.DataFrame, Q: dict) -> pd.DataFrame:
    rows = []
    for u in ent.itertuples():
        s = _sym(u.pair)
        b, tk, (t, p, a) = bars(s), tick(s), prints(s)
        sig, op = b.close.get(u.open_date - M15), b.open.get(u.open_date)
        for k in KS:
            L = math.floor(sig * (1 - k / 1e4) / tk) * tk
            for w in WS:
                nb = max(1, math.ceil(w / 15))
                low = b.low.loc[u.open_date:u.open_date + (nb - 1) * M15].min()
                f = _fill(t, p, a, _ms(u.open_date), _ms(u.open_date) + w * 60_000, L, Q[s]["bid"] + u.size, True)
                rows.append({"pair": u.pair, "open_date": u.open_date, "k": k, "W": w, "L": L, "marketable": bool(L >= op),
                             **f, **{f"c{c}": bool(low <= L * (1 - c / 1e4)) for c in CS}})
    return pd.DataFrame(rows)


def tp_rows(tp: pd.DataFrame, Q: dict) -> pd.DataFrame:
    rows = []
    for u in tp.itertuples():
        s = _sym(u.pair)
        b, tk, (t, p, a) = bars(s), tick(s), prints(s)
        T = math.ceil(b.open[u.open_date] * (1 + TP) / tk) * tk
        high = b.high.loc[u.open_date:u.close_date].max()
        f = _fill(t, p, a, _ms(u.open_date), _ms(u.close_date + M15), T, Q[s]["ask"] + u.size, False)
        rows.append({"pair": u.pair, "open_date": u.open_date, "group": "take_profit" if u.exit_reason == "take_profit" else "other",
                     **f, **{f"c{c}": bool(high >= T * (1 + c / 1e4)) for c in CS}})
    return pd.DataFrame(rows)


def _print_extreme(sym, t0, t1, low: bool):
    t, p, _ = prints(sym)
    i0, i1 = np.searchsorted(t, _ms(t0), "left"), np.searchsorted(t, _ms(t1), "left")
    return (p[i0:i1].min() if low else p[i0:i1].max()) if i1 > i0 else np.nan


def check() -> int:
    ent, tp = units()
    res = {}
    miss_bar = sum(1 for u in ent.itertuples()
                   if (u.open_date - M15) not in bars(_sym(u.pair)).index or u.open_date not in bars(_sym(u.pair)).index)
    no_print = 0
    for u in ent.itertuples():
        t = prints(_sym(u.pair))[0]
        i0, i1 = np.searchsorted(t, _ms(u.open_date) - 3_600_000), np.searchsorted(t, _ms(u.open_date) + 3_600_000)
        no_print += i1 == i0
    res["entries"] = int(len(ent))
    res["tp_units"] = int(len(tp))
    res["missing_bars"] = int(miss_bar)
    res["no_print_share"] = round(no_print / len(ent), 4)
    d_low = np.array([abs(_print_extreme(_sym(u.pair), u.open_date, u.open_date + M15, True) / bars(_sym(u.pair)).low[u.open_date] - 1)
                      for u in ent.itertuples()]) * 1e4
    d_high = np.array([abs(_print_extreme(_sym(u.pair), u.open_date, u.close_date + M15, False) /
                           bars(_sym(u.pair)).high.loc[u.open_date:u.close_date].max() - 1) for u in tp.itertuples()]) * 1e4
    res["entry_low_within_5bp"] = round(float(np.mean(d_low <= 5)), 4)
    res["entry_low_diff_bp_median"] = round(float(np.nanmedian(d_low)), 3)
    res["tp_high_within_5bp"] = round(float(np.mean(d_high <= 5)), 4)
    res["tp_high_diff_bp_median"] = round(float(np.nanmedian(d_high)), 3)
    q = queues()
    res["depth_snapshots"] = {s: q["measured"][s]["n"] for s in DEPTH_SYMS}
    res["r"] = q["r"]
    res["ticks"] = {s: tick(s) for s in sorted({_sym(p) for p in ent.pair})}
    ok = {"bars": miss_bar == 0, "prints": res["no_print_share"] <= 0.01,
          "entry_low": res["entry_low_within_5bp"] >= 0.99, "tp_high": res["tp_high_within_5bp"] >= 0.99,
          "depth": all(n >= 500 for n in res["depth_snapshots"].values()),
          "r": all(np.isfinite(v) and v > 0 for v in q["r"].values())}
    res["checks"], res["pass"] = ok, all(ok.values())
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument_part1.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (OUT / "queues.json").write_text(json.dumps(q, indent=1) + "\n")
    print(json.dumps(res, indent=1, default=float))
    return 0 if res["pass"] else 1


def _agree(g: pd.DataFrame, truth: str) -> dict:
    out = {}
    for c in CS:
        cc = g[f"c{c}"]
        out[f"c{c}"] = {"agree": round(float((cc == g[truth]).mean()), 4),
                        "false_fill": round(float((cc & ~g[truth]).mean()), 4),
                        "false_miss": round(float((~cc & g[truth]).mean()), 4)}
    return out


def _c_star(ag: dict) -> int:
    best = max(v["agree"] for v in ag.values())
    return max(int(k[1:]) for k, v in ag.items() if v["agree"] == best)


def calibrate() -> int:
    inst = json.loads((OUT / "instrument_part1.json").read_text())
    if not inst["pass"]:
        print("instrument failed -- INCONCLUSIVE, calibration not computed")
        return 1
    q = json.loads((OUT / "queues.json").read_text())["Q"]
    ent, tp = units()
    e, x = entry_rows(ent, q), tp_rows(tp, q)
    res = {"label": "CALIBRATION, no P&L (preregistration_part1.json)", "entries": {}, "tp": {}}
    for (k, w), g in e.groupby(["k", "W"]):
        rest = g[~g.marketable]
        ag = {tr: _agree(rest, tr) for tr in ("qmed", "strict", "touch")}
        res["entries"][f"k{k}_W{w}"] = {
            "units": int(len(g)), "marketable_share": round(float(g.marketable.mean()), 4), "resting": int(len(rest)),
            "fill_share_resting": {tr: round(float(rest[tr].mean()), 4) for tr in ("strict", "qmed", "touch")},
            "fill_share_all_incl_marketable": round(float((g.marketable | g.qmed).mean()), 4),
            "qmed_minutes_median": None if not rest.qmed.any() else round(float(rest.qmed_min.dropna().median()), 2),
            "candle_vs": ag, "c_star": _c_star(ag["qmed"])}
    agx = {tr: _agree(x, tr) for tr in ("qmed", "strict", "touch")}
    res["tp"] = {"units": int(len(x)),
                 "fill_share": {grp: {tr: round(float(g[tr].mean()), 4) for tr in ("strict", "qmed", "touch")} | {"n": int(len(g))}
                                for grp, g in x.groupby("group")},
                 "candle_vs": agx, "c_star": _c_star(agx["qmed"])}
    res["fixed_for_part2"] = {"entry": {"k": 0, "W": 15, "c": res["entries"]["k0_W15"]["c_star"]}, "tp_c": res["tp"]["c_star"]}
    res["phase_A_rule_c1_W15"] = {f"k{k}": res["entries"][f"k{k}_W15"]["candle_vs"]["qmed"]["c1"] for k in KS}
    (OUT / "calibration_part1.json").write_text(json.dumps(res, indent=1) + "\n")
    e.to_csv(OUT / "entry_units.csv.gz", index=False)
    x.to_csv(OUT / "tp_units.csv.gz", index=False)
    print(json.dumps(res, indent=1))
    return 0


def amend1() -> int:
    """amendment 1: post-only entries, P = min(L_k, open rounded down to the tick - 1 tick); never marketable"""
    inst = json.loads((OUT / "instrument_part1.json").read_text())
    if not inst["pass"]:
        print("instrument failed -- INCONCLUSIVE")
        return 1
    Q = json.loads((OUT / "queues.json").read_text())["Q"]
    ent, _ = units()
    rows = []
    for u in ent.itertuples():
        s = _sym(u.pair)
        b, tk, (t, p, a) = bars(s), tick(s), prints(s)
        sig, op = b.close[u.open_date - M15], b.open[u.open_date]
        for k in KS:
            P = min(math.floor(sig * (1 - k / 1e4) / tk) * tk, math.floor(op / tk) * tk - tk)
            for w in WS:
                nb = max(1, math.ceil(w / 15))
                low = b.low.loc[u.open_date:u.open_date + (nb - 1) * M15].min()
                f = _fill(t, p, a, _ms(u.open_date), _ms(u.open_date) + w * 60_000, P, Q[s]["bid"] + u.size, True)
                rows.append({"pair": u.pair, "open_date": u.open_date, "k": k, "W": w, "P": P,
                             "below_open_bp": round(1e4 * (1 - P / op), 2), **f,
                             **{f"c{c}": bool(low <= P * (1 - c / 1e4)) for c in CS}})
    e = pd.DataFrame(rows)
    res = {"label": "AMENDMENT 1, post-only entries, no P&L", "entries": {}}
    for (k, w), g in e.groupby(["k", "W"]):
        ag = {tr: _agree(g, tr) for tr in ("qmed", "strict", "touch")}
        res["entries"][f"k{k}_W{w}"] = {
            "units": int(len(g)), "below_open_bp_median": round(float(g.below_open_bp.median()), 2),
            "fill_share": {tr: round(float(g[tr].mean()), 4) for tr in ("strict", "qmed", "touch")},
            "qmed_minutes_median": None if not g.qmed.any() else round(float(g.qmed_min.dropna().median()), 2),
            "candle_vs": ag, "c_star": _c_star(ag["qmed"])}
    po = res["entries"]["k0_W15"]
    res["part2_entry"] = ({"type": "post_only", "k": 0, "W": 15, "c": po["c_star"]} if po["fill_share"]["qmed"] >= 0.80 else
                          {"type": "limit_at_signal_close", "k": 0, "W": 15, "c": 1})
    (OUT / "calibration_amendment1.json").write_text(json.dumps(res, indent=1) + "\n")
    e.to_csv(OUT / "entry_units_postonly.csv.gz", index=False)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "calibrate": calibrate, "amend1": amend1}[sys.argv[1]]())
