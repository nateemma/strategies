"""122: instrument check and verdict of the combined strategy (preregistration.json).

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -m research.long_short.verdict check|verdict
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.long_short import lists as L
from research.long_short.data import coins
from research.long_short.run import RUNS, plan

OUT = Path(__file__).resolve().parent / "out"
ERA = {k: v[2] for k, v in L.su.ERA.items()}
H, N_PL = ("early", "late"), 200


@lru_cache(maxsize=None)
def book(name: str) -> pd.DataFrame:
    rows = []
    for j in plan(name):
        d = pd.read_feather(RUNS / j["name"] / f"{j['period']}_s{j['seed']}_c{j['clock']}.feather")
        rows.append(d.assign(period=j["period"], seed=j["seed"], clock=j["clock"]))
    d = pd.concat(rows, ignore_index=True)
    d["coin"] = d.pair.str.split("/").str[0]
    o = d.open_date.dt.tz_localize(None)
    d["era"] = np.select([o < "2023-01-01", o < "2024-12-21", o < "2026-09-07"], ["y22", "early", "late"], "f15")
    d["usd"] = price(d)
    return d


def price(d: pd.DataFrame) -> pd.Series:
    first = d.orders.map(lambda x: next(o["order_filled_timestamp"] for o in json.loads(x) if o["ft_is_entry"]))
    maker = ~d.is_short & (pd.to_datetime(first, unit="ms", utc=True) < d.open_date + pd.Timedelta("15min"))
    k = d.close_rate / d.open_rate
    gross = np.where(d.is_short, 1 - k, k - 1)
    stop = d.exit_reason.isin(["stop_loss", "trailing_stop_loss"])
    cost = np.where(maker, .0002, .0008) + (.0008 + .001 * stop) * k
    return d.stake_amount * (gross - cost) + d.funding_fees


def yr(d: pd.DataFrame, books: int) -> dict:
    return {e: round(float(d.usd[d.era == e].sum()) / 100 / n / books, 2) for e, n in ERA.items()}


def n_books(name: str) -> int:
    return len({(j["seed"], j["clock"]) for j in plan(name)})


def fall(d: pd.DataFrame) -> float:
    """the largest fall in % from a peak of 10,000 plus the profits so far, worst seed and hour"""
    w = 0.0
    for _, g in d.groupby(["seed", "clock"]):
        e = 10000 + np.r_[0, g.sort_values("close_date").usd.cumsum()]
        w = max(w, float(100 * (1 - e / np.maximum.accumulate(e)).max()))
    return round(w, 2)


def check() -> int:
    r: dict = {"missing": [], "problems": []}
    longs = set(coins()[0])
    for n in ("both", "long", "shorts", "both_d", "long_d", "both_x"):
        miss = [f"{j['period']}_s{j['seed']}_c{j['clock']}" for j in plan(n) if not (RUNS / j["name"] / f"{j['period']}_s{j['seed']}_c{j['clock']}.feather").is_file()]
        r["missing"] += [f"{n} {m}" for m in miss]
        if miss:
            continue
        d = book(n)
        g = d.groupby(["period", "seed", "clock", "is_short"]).size().unstack(fill_value=0)
        want = len(plan(n))
        for side in ([False] if n.startswith("long") else [True] if n == "shorts" else [False, True]):
            if side not in g or (g[side] == 0).any() or len(g) != want:
                r["problems"].append(f"{n}: a period without {'shorts' if side else 'longs'}")
        if (d.is_short == d.coin.isin(longs)).any() or (d.open_date >= "2026-11-25").any() or (d.stake_amount[d.is_short] > 300.01).any():
            r["problems"].append(f"{n}: wrong coin, date or stake")
        r[n] = {"trades": len(d), "shorts": int(d.is_short.sum())}
    r["sc001"] = json.loads((OUT / "sc001.json").read_text())["gate_pass"]
    p = json.loads((OUT / "parity.json").read_text())
    r["sc010"] = p["share_same_entry"] >= .995 and p["share_same_exit"] >= .995
    r["pass"] = not r["missing"] and not r["problems"] and r["sc001"] and r["sc010"]
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1)[:3000])
    return 0 if r["pass"] else 1


def moved(i: int) -> dict:
    """the short side with each period's signals moved by the same random number of whole days"""
    g, tot = np.random.default_rng([122, max(i, 0)]), dict.fromkeys(ERA, 0.0)
    for p, (a, z, _, _) in L.periods().items():
        days = (pd.Timestamp(z) - pd.Timestamp(a)).days
        k = int(g.integers(5, days - 5)) if i >= 0 else 0
        for c in L.su.CLOCKS:
            sig, y, busy = _arrays(p, c)
            x = L.su._take(np.roll(sig, 6 * k, axis=0) & np.isfinite(y), busy)
            e = "y22" if p.startswith("y22") else "f15" if p == "f15" else "early" if a < "20241221" else "late"
            tot[e] += 3 * float(y[x].sum())
    return {e: v / ERA[e] / 4 for e, v in tot.items()}


@lru_cache(maxsize=None)
def _arrays(p: str, c: int) -> tuple:
    a, z, _, _ = L.periods()[p]
    t = pd.date_range(pd.Timestamp(a), pd.Timestamp(z), freq="4h", inclusive="left") + pd.Timedelta(hours=c)
    K = [L.su.coin(s, c).reindex(t) for s in L.short_list(p)]
    return (np.column_stack([(k.sig == 1).to_numpy() for k in K]), np.column_stack([k.y.to_numpy(float) for k in K]),
            np.column_stack([np.nan_to_num(k.busy.to_numpy(float)).astype(np.int64) for k in K]))


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    from research.cash_hurdle.cash import add_floor

    r: dict = {"basis": json.loads((OUT.parent / "preregistration.json").read_text())["metric"], "books": {}}
    for n in ("both", "long", "shorts", "both_d", "long_d", "both_x"):
        d, k = book(n), n_books(n)
        r["books"][n] = {"net": yr(d, k), "largest_fall": fall(d), "trades_per_book": round(len(d) / k), "longs": yr(d[~d.is_short], k), "shorts": yr(d[d.is_short], k),
                         "by_clock": {int(c): yr(g, g.seed.nunique()) for c, g in d.groupby("clock")}, "by_seed": {int(s): yr(g, g.clock.nunique()) for s, g in d.groupby("seed")}}
    b, lo = r["books"]["both"]["net"], r["books"]["long"]["net"]
    r["cash_floor"] = {n: add_floor({e: r["books"][n]["net"][e] for e in H}, basis=n) for n in ("both", "both_d", "long", "long_d")}
    pl = pd.DataFrame([moved(i) for i in range(N_PL)])
    real = moved(-1)
    r["sc008"] = {"rule": {e: round(v, 2) for e, v in real.items()}, "copies_10_50_90": {e: pl[e].quantile([.1, .5, .9]).round(2).tolist() for e in pl},
                  "copies_beaten_pct": round(100 * float((pl[list(H)].mean(axis=1) < np.mean([real[e] for e in H])).mean()), 1)}
    B, S, LO = book("both"), book("shorts"), book("long")
    key = ["period", "clock", "coin", "open_date"]
    r["lost_to_a_full_wallet_pct"] = {
        "shorts": round(100 * (1 - B[B.is_short & (B.seed == 1)][key].merge(S[key]).shape[0] / len(S)), 1),
        "longs": round(100 * (1 - B[~B.is_short][["period", "seed", "clock", "coin", "open_date"]].merge(LO[["period", "seed", "coin", "open_date"]]).shape[0] / (4 * len(LO))), 1)}
    w = B.assign(w=B.close_date.dt.tz_localize(None).dt.to_period("W")).pivot_table(index="w", columns="is_short", values="usd", aggfunc="sum").fillna(0)
    r["weekly_correlation"] = round(float(w[True].corr(w[False])), 2)
    s = B[B.is_short]
    best = s[s.era.isin(H)].groupby("coin").usd.sum().idxmax()
    r["best_short_coin"], r["without_it"] = best, yr(B[~((B.coin == best) & B.is_short)], n_books("both"))
    r["rules"] = {"SC-005": r["cash_floor"]["both"]["met"], "SC-006": b["y22"] >= -15 and r["books"]["both"]["largest_fall"] <= 25,
                  "SC-007": b["y22"] > lo["y22"] and max(b[e] - lo[e] for e in H) > 0 and min(b[e] - lo[e] for e in H) >= -1, "SC-008": r["sc008"]["copies_beaten_pct"] >= 90}
    r["verdict"] = "CANDIDATE (provisional)" if all(r["rules"].values()) else "NOT_KEPT: " + ", ".join(k for k, v in r["rules"].items() if not v)
    (OUT / "verdict.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
