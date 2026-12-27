"""113 the one-day funding signal with fewer trades (research/funding_hold/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.funding_hold.fh check|verdict
"""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.crowded_longs import cl
from research.rv_unseen import rv
from research.short_ideas import si
from research.short_side import ss

OUT = Path(__file__).resolve().parent / "out"
ARMS = {"KH5": 5, "KH7": 7}                                     # a held coin stays while it ranks in the first K of 10 on its side
N_PL, H, SIDE = 200, ("early", "late"), 0.5 / 3


def step(z: pd.Series, short: list, long: list, k: int) -> tuple[list, list]:
    """one panel, one day: drop what left its first k, then fill up to three from the three most extreme"""
    o = z.dropna().sort_values(kind="stable").index.tolist()
    if len(o) < 6:
        return [], []
    k = min(k, len(o) - 3)                                      # with fewer than 10 coins the two sides must not overlap
    short, long = [s for s in short if s in o[-k:]], [s for s in long if s in o[:k]]
    new_s = [s for s in o[::-1][:3] if s not in short][:3 - len(short)]
    long = [s for s in long if s not in new_s]
    new_l = [s for s in o[:3] if s not in long][:3 - len(long)]
    return [s for s in short if s not in new_l] + new_s, long + new_l


@lru_cache(maxsize=None)
def path(arm: str, p: int, era: str, drop: tuple = ()) -> tuple:
    """(day, panel, shorts, longs) for every day of an era; starts empty"""
    a, z = si.eras()[era]
    u, Z, out, s, l = rv._uni(drop), cl.rates()["z"], [], [], []
    for d in pd.date_range(a, min(z, pd.Timestamp("2026-11-30")))[:-1]:
        panel = u[d.strftime("%Y-%m")][p * 10:p * 10 + 10]
        s, l = step(Z.loc[d].reindex(panel), s, l, ARMS[arm])
        out.append((d, tuple(panel), tuple(s), tuple(l)))
    return tuple(out)


def signal(arm: str, p: int, era: str, seed: int | None = None, drop: tuple = ()) -> pd.DataFrame:
    rows = {}
    for d, panel, s, l in path(arm, p, era, drop):
        w = pd.Series(0.0, list(panel))
        w[list(s)], w[list(l)] = -SIDE, SIDE
        if seed is not None:                                    # coins trade places by a fixed random pairing, as in 111
            a, b = (sorted(panel, key=lambda c: hashlib.sha256(f"{seed}|{x}|{c}".encode()).digest()) for x in "ab")
            w = pd.Series(w[b].to_numpy(), a)
        rows[d] = w
    return pd.DataFrame.from_dict(rows, orient="index").reindex(index=pd.DatetimeIndex(list(rows)), columns=rv.market()["ex"].columns).fillna(0.0)


def held(w: pd.DataFrame, px: np.ndarray) -> np.ndarray:
    """units stay fixed while the side stays the same; sizes are reset on the first of each month"""
    v, u = w.to_numpy(), np.zeros(w.shape)
    for i in range(len(v)):
        u[i] = v[i] * rv.W / px[i]
        if i and w.index[i].day != 1:
            keep = np.sign(v[i]) == np.sign(u[i - 1])
            u[i, keep] = u[i - 1, keep]
    return u


def book(arm: str, seed: int | None = None, drop: tuple = (), eras: tuple | None = None) -> tuple[pd.DataFrame, dict, dict]:
    parts, coin, pan = [], {}, {}
    for e in eras or si.eras():
        P = [rv.run(p, e, sig=signal(arm, p, e, seed, drop), hold=held) for p in range(3)]
        d = pd.DataFrame(P[0].drop(columns=cl.NUM))
        d.attrs = {}
        d[cl.NUM] = sum(x[cl.NUM].to_numpy() for x in P) / 3
        parts.append(d)
        coin[e] = pd.concat([x.attrs["coin"] for x in P]).groupby(level=0).sum() / 3
        pan[e] = [ss._pct(x)[e] for x in P]
    return pd.concat(parts, ignore_index=True), coin, pan


def _cost(a: tuple) -> dict:
    return ss._pct(book(a[0], seed=a[1], eras=("y22", *H))[0], "cost3")


def check() -> int:
    """positions and trading cost only; no P&L"""
    out: dict = {"111_instrument": json.loads((cl.OUT / "instrument.json").read_text())["pass"], "arms": {}}
    bad = 0
    Z = cl.rates()["z"]
    for arm, k in ARMS.items():
        days, sides = [], []
        for e in si.eras():
            for p in range(3):
                run: dict = {}
                for d, panel, s, l in path(arm, p, e):
                    o = Z.loc[d].reindex(list(panel)).dropna().sort_values(kind="stable").index.tolist()
                    q = min(k, len(o) - 3)
                    bad += int(len(o) >= 6 and (len(s) != 3 or len(l) != 3 or bool(set(s) & set(l)) or not set(s) <= set(o[-q:]) or not set(l) <= set(o[:q])))
                    now = {(c, -1) for c in s} | {(c, 1) for c in l}
                    days += [run.pop(c) for c in list(run) if c not in now]
                    for c in now:
                        run[c] = run.get(c, 0) + 1
                    sides.append(len(s) == 3 == len(l))
        c = ss._pct(book(arm)[0], "cost3")
        pl = pd.DataFrame([_cost((arm, j)) for j in range(10)]).median()
        out["arms"][arm] = {"mean_days_held": round(float(np.mean(days)), 1), "full_days_pct": round(100 * float(np.mean(sides)), 1),
                            "cost_pct_per_year": c, "placebo_cost_over_arm": {e: round(float(pl[e] / c[e]), 2) for e in pl.index}}
    out["rule_broken_days"] = bad
    # stepping on data cut at a date gives the same positions: the path only ever reads that day's row
    cut = path("KH5", 0, "early")[:200]
    s, l = [], []
    for d, panel, x, y in cut:
        s, l = step(Z.loc[:d].iloc[-1].reindex(list(panel)), s, l, 5)
        bad += int((tuple(s), tuple(l)) != (x, y))
    out["days_in_order"] = all(signal(a, p, e).index.is_monotonic_increasing for a in ARMS for p in range(3) for e in si.eras())
    out["pass"] = bool(out["111_instrument"] and bad == 0 and out["days_in_order"] and all(a["full_days_pct"] >= 97 and all(.8 <= v <= 1.25 for v in a["placebo_cost_over_arm"].values()) for a in out["arms"].values()))
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


def _pl(a: tuple) -> dict:
    return ss._pct(book(a[0], seed=a[1], eras=("y22", *H))[0])


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no P&L read")
        return 1
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from research.cash_hurdle.cash import add_floor
    res: dict = {"basis": "%/yr of a 10,000 wallet in the halves, totals for 2022 and f15; Binance USD-M, taker 0.05 %, 3 bp spread, funding; mean of three 10-coin panels", "arms": {}}
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as ex:
        for a in ARMS:
            d, coin, pan = book(a)
            r = cl.describe(d, coin)
            n = r["net"]
            r["panels"], r["net_without_best_coin"] = pan, ss._pct(book(a, drop=(r["best_coin"],))[0])
            pl = pd.DataFrame(list(ex.map(_pl, [(a, k) for k in range(N_PL)], chunksize=5)))
            r["placebos_beaten_pct"] = {e: round(100 * float((pl[e] < n[e]).mean()), 1) for e in pl}
            r["placebo_10_50_90"] = {e: [round(float(q), 2) for q in pl[e].quantile([.1, .5, .9])] for e in pl}
            r["together_half"], r["together_full"] = cl.together(d, .5), cl.together(d, 1.)
            c = {"a_halves": all(n[e] > 0 for e in H), "a_2022": n["y22"] > 0, "b_placebos": min(r["placebos_beaten_pct"][e] for e in H) >= 90,
                 "c_half_size_together": cl.helps(r["together_half"]), "d_without_best_coin": all(r["net_without_best_coin"][e] > 0 for e in H),
                 "e_panels": all(sum(v > 0 for v in pan[e]) >= 2 for e in H)}
            r["conditions"], r["cash_floor"] = c, add_floor({e: n[e] for e in H}, basis=res["basis"])
            r["verdict"] = "EDGE" if all(c.values()) else "LEANS" if c["a_halves"] else "NO_EDGE"
            res["arms"][a] = r
            print(a, json.dumps(r, default=str), flush=True)
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
