"""111 crowded longs: does high funding mark coins worth shorting? (research/crowded_longs/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.crowded_longs.cl fetch|check|verdict
"""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.rv_unseen import rv
from research.short_ideas import si
from research.short_side import ss

HERE = Path(__file__).resolve().parent
OUT, MAN = HERE / "out", HERE / "manifest.json"
ARMS = {"CN7": 7, "CZ1": 1, "CX7": 7}                           # arm: days held
CROWDED, N_PL, H = 21 * 0.0003, 200, ("early", "late")
NUM = ["gross", "funding", "cost", "cost3", "turnover", "net", "net1", "net10", "long_leg", "short_leg"]


def fetch() -> int:
    """funding of the month before a coin joins the list; prices are 109's"""
    u = json.loads(rv.UNI.read_text())
    x = rv._extra()
    prev = {m: (pd.Timestamp(m + "-01") - pd.Timedelta("1D")).strftime("%Y-%m") for m in u}
    rv.download(set(), {(s, k) for m in u for s in [*u[m], *x[m]] for k in (prev[m], m)}, MAN)
    return 0


@lru_cache(maxsize=None)
def rates() -> dict:
    """per coin, per day at 00:00 UTC, from settlements up to then: 7-day and 14-day sums, and yesterday against the coin's last 30 days"""
    by: dict = {}
    for n in json.loads(MAN.read_text())["files"]:
        by.setdefault(n.split("USDT-")[0], []).append(n)
    idx, out = pd.date_range("2022-01-01", "2026-11-30"), {"s7": {}, "s14": {}, "z": {}}
    for s, names in by.items():
        f = pd.concat([ss._zip_csv(ss.FU / f"{s}USDT" / n, header=0, skiprows=0) for n in sorted(names)])
        t = pd.DatetimeIndex(pd.to_datetime(f.calc_time, unit="ms")).floor("1min")
        day = (t - pd.Timedelta("1min")).normalize() + rv.DAY   # a settlement at 00:00 is known at 00:00
        d = pd.Series(f.last_funding_rate.to_numpy(float), day).groupby(level=0).sum()
        d = d.reindex(pd.date_range(d.index[0], d.index[-1]))
        out["s7"][s] = d.rolling(7).sum().reindex(idx)
        out["s14"][s] = d.rolling(14).sum().reindex(idx)
        p = d.shift(1).rolling(30, min_periods=20)
        out["z"][s] = ((d - p.mean()) / p.std().where(lambda v: v > 1e-9)).reindex(idx)
    return {k: pd.DataFrame(v) for k, v in out.items()}


def weights(arm: str, panel: list, d: pd.Timestamp, seed: int | None) -> pd.Series:
    R = rates()
    f = (R["z"] if arm == "CZ1" else R["s7"]).loc[d].reindex(panel)
    if arm == "CN7":
        f = f + 1e-4 * R["s14"].loc[d].reindex(panel)           # breaks ties at the exchange's default rate
    w = pd.Series(0.0, panel)
    ok = f.dropna().sort_values(kind="stable")
    if arm == "CX7":
        top = ok[ok > CROWDED].index[-3:]
        w[top] -= 0.5 / 3
        w += len(top) * 0.5 / 3 / len(panel)
    elif len(ok) >= 6:
        w[ok.index[-3:]] = -0.5 / 3
        w[ok.index[:3]] = 0.5 / 3
    if seed is not None:
        a, b = (sorted(panel, key=lambda s: hashlib.sha256(f"{seed}|{x}|{s}".encode()).digest()) for x in "ab")
        w = pd.Series(w[b].to_numpy(), a)
    return w


def table(fn, era: str, cols: pd.Index) -> pd.DataFrame:
    a, z = si.eras()[era]
    idx = pd.date_range(a, min(z, pd.Timestamp("2026-11-30")))[:-1]
    return pd.DataFrame.from_dict({d: fn(d) for d in idx}, orient="index").reindex(index=idx, columns=cols).fillna(0.0)


def book(arm: str, seed: int | None = None, drop: tuple = (), eras: tuple | None = None) -> tuple[pd.DataFrame, dict, dict]:
    u, cols, parts, coin, pan = rv._uni(drop), rv.market()["ex"].columns, [], {}, {}
    for e in eras or si.eras():
        P = [rv.run(p, e, sig=table(lambda d, p=p: weights(arm, u[d.strftime("%Y-%m")][p * 10:p * 10 + 10], d, seed), e, cols), hold=ARMS[arm]) for p in range(3)]
        d = pd.DataFrame(P[0].drop(columns=NUM))
        d.attrs = {}
        d[NUM] = sum(x[NUM].to_numpy() for x in P) / 3
        parts.append(d)
        coin[e] = pd.concat([x.attrs["coin"] for x in P]).groupby(level=0).sum() / 3
        pan[e] = [ss._pct(x)[e] for x in P]
    return pd.concat(parts, ignore_index=True), coin, pan


def together(d: pd.DataFrame, f: float) -> dict:
    out = {}
    for s in (1, 2):
        L = ss._long(s)
        y = d[d.era != "f15"][["era", "net", "close_date"]]
        T = pd.concat([L, y.assign(net=y.net * f)], ignore_index=True)
        out[s] = {"long": ss._pct(L), "both": ss._pct(T), "dd22": [ss._dd(L[L.era == "y22"]), ss._dd(T[T.era == "y22"])],
                  "dd2326": [ss._dd(L[L.era.isin(H)]), ss._dd(T[T.era.isin(H)])]}
    return out


def helps(t: dict) -> bool:
    return all(x["both"]["y22"] > x["long"]["y22"] and x["dd22"][1] <= x["dd22"][0] and x["dd2326"][1] <= x["dd2326"][0] + 2 for x in t.values())


def describe(d: pd.DataFrame, coin: dict) -> dict:
    m = d[d.era.isin(H)].groupby(d.open_date.dt.to_period("M")).net.sum()
    yr = {**ss.YEARS, "y22": 1.0, "f15": 1.0}
    tot = (coin["early"] / yr["early"]).add(coin["late"] / yr["late"], fill_value=0)
    return {"net": ss._pct(d), **{k: ss._pct(d, k) for k in ("net1", "net10", "gross", "funding", "cost3", "long_leg", "short_leg")},
            "drawdown": {"y22": ss._dd(d[d.era == "y22"]), "2023_26": ss._dd(d[d.era.isin(H)])},
            "worst_day_pct": {e: round(float(g.net.min()) / 100, 1) for e, g in d.groupby("era")},
            "by_quarter_pct": (d.groupby(d.open_date.dt.to_period("Q").astype(str)).net.sum() / 100).round(1).to_dict(),
            "months_positive": [int((m > 0).sum()), len(m)], "best3_months_share": round(float(m.nlargest(3).sum() / m.sum()), 2), "best_coin": str(tot.idxmax())}


def check() -> int:
    out: dict = {"109_instrument": json.loads((rv.OUT / "instrument.json").read_text())["pass"]}
    R, u = rates(), json.loads(rv.UNI.read_text())
    cols = rv.market()["ex"].columns
    miss, act = {}, {}
    for a in ARMS:
        w = {e: [table(lambda d, p=p: weights(a, u[d.strftime("%Y-%m")][p * 10:p * 10 + 10], d, None), e, cols) for p in range(3)] for e in si.eras()}
        act[a] = {e: round(float(np.mean([(x != 0).any(axis=1).mean() for x in v])), 3) for e, v in w.items()}
        miss[a] = float(max(x.sum(axis=1).abs().max() for v in w.values() for x in v))
    out["share_of_days_active"], out["largest_net_exposure"] = act, miss
    k = "s7"
    have = [R[k].loc[d, s] == R[k].loc[d, s] for d in R[k].index[:-1] for s in u[d.strftime("%Y-%m")]]
    out["member_days_with_7d_funding_pct"] = round(100 * float(np.mean(have)), 2)
    # truncation: the same numbers from raw files cut at a date
    bad = 0
    for s in ("BTC", "DOGE", "ADA"):
        f = pd.concat([ss._zip_csv(ss.FU / f"{s}USDT" / n, header=0, skiprows=0) for n in sorted(json.loads(MAN.read_text())["files"]) if n.startswith(f"{s}USDT-")])
        t = pd.DatetimeIndex(pd.to_datetime(f.calc_time, unit="ms")).floor("1min")
        for d in ("2022-07-05", "2024-03-10", "2026-02-02"):
            D = pd.Timestamp(d)
            g = f.last_funding_rate.to_numpy(float)[(t <= D) & (t > D - 7 * rv.DAY)]
            v = R["s7"].loc[D].get(s)
            bad += int(v == v and abs(g.sum() - v) > 1e-9)
    out["weekly_funding_differs_from_raw"] = bad
    out["pass"] = bool(out["109_instrument"] and bad == 0 and max(miss.values()) < 1e-9 and out["member_days_with_7d_funding_pct"] >= 97
                       and all(act[a][e] > .9 for a in ("CN7", "CZ1") for e in si.eras()))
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
            r = describe(d, coin)
            n = r["net"]
            r["panels"] = pan
            r["net_without_best_coin"] = ss._pct(book(a, drop=(r["best_coin"],))[0])
            pl = pd.DataFrame(list(ex.map(_pl, [(a, k) for k in range(N_PL)], chunksize=5)))
            r["placebos_beaten_pct"] = {e: round(100 * float((pl[e] < n[e]).mean()), 1) for e in pl}
            r["placebo_10_50_90"] = {e: [round(float(q), 2) for q in pl[e].quantile([.1, .5, .9])] for e in pl}
            r["together_half"], r["together_full"] = together(d, .5), together(d, 1.)
            c = {"a_halves": all(n[e] > 0 for e in H), "a_2022": n["y22"] > 0, "b_placebos": min(r["placebos_beaten_pct"][e] for e in H) >= 90,
                 "c_half_size_together": helps(r["together_half"]), "d_without_best_coin": all(r["net_without_best_coin"][e] > 0 for e in H),
                 "e_panels": all(sum(v > 0 for v in pan[e]) >= 2 for e in H)}
            r["conditions"], r["cash_floor"] = c, add_floor({e: n[e] for e in H}, basis=res["basis"])
            r["verdict"] = "EDGE" if all(c.values()) else "LEANS" if c["a_halves"] else "NO_EDGE"
            if a == "CX7":
                r["verdict"] = "not judged (too rare, amendment 1)"
            res["arms"][a] = r
            print(a, json.dumps(r, default=str), flush=True)
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit({"fetch": fetch, "check": check, "verdict": verdict}[sys.argv[1]]())
