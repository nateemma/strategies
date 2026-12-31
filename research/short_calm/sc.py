"""128 should 117's short rule skip the most volatile coins? (research/short_calm/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_calm.sc check|verdict
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.rv_unseen import rv
from research.short_old_years import soy
from research.short_side import ss
from research.short_unseen import su

OUT = Path(__file__).resolve().parent / "out"
DAY, TOP, N_PL = pd.Timedelta("1D"), .2, 200
YEARS = {"2020-21": soy.ALL, "y22": 1.0, "early": su.ERA["early"][2], "late": su.ERA["late"][2], "f15": 1.0}
JUDGED = ("2020-21", "early", "late")
OLD_ERA = {"2020-21": ("2020-06-01", "2022-01-01", soy.ALL)}


# ---------------------------------------------------------------------------------------------------- the filter

@lru_cache(maxsize=None)
def closes(book: str) -> pd.DataFrame:
    if book != "old":
        return rv.days()[0]
    c: dict = {}
    for n in json.loads(soy.L.META.read_text())["files"]:
        s = n.split("USDT-1d-")[0]
        d = ss._zip_csv(rv.K1D / s / n, usecols=range(8), names=ss.D.COLS)
        c.setdefault(s, []).append(pd.Series(d.close.astype(float).to_numpy(), pd.to_datetime(d.open_time.astype("int64"), unit="ms")))
    f = pd.DataFrame({s: (y := pd.concat(v))[~y.index.duplicated()].sort_index() for s, v in c.items()})
    return f.reindex(pd.date_range(f.index[0], f.index[-1]))


def flags(C: pd.DataFrame, lists: dict, top: float = TOP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(coin-day is above the month's line, volatility) at 00:00 UTC"""
    v = np.log(C).diff().rolling(7, min_periods=5).std()
    v.index = v.index + DAY
    f = pd.DataFrame(False, v.index, v.columns)
    for m, coins in lists.items():
        a = pd.Timestamp(m)
        w = (v.index >= a) & (v.index < a + pd.offsets.MonthBegin(1))
        back = v.loc[(v.index >= a - 365 * DAY) & (v.index < a), coins].to_numpy()
        f.loc[w, coins] = (v.loc[w, coins] > np.nanquantile(back, 1 - top)).to_numpy()
    return f, v


# ---------------------------------------------------------------------------------------------------- the book

@lru_cache(maxsize=None)
def grids(side: float = su.SIDE) -> dict:
    """both books' grids; 119's needs 118's code pointed at its own files, so it is built last"""
    if grids.cache_info().currsize:
        raise RuntimeError("one cost per process: 119's files are in use")
    ten = {m: list(ss.SYMS) for m in su.UNI}
    G = {"new": [soy.grid(c, su.UNI, su.ERA, side) for c in su.CLOCKS], "ten": [soy.grid(c, ten, su.ERA, side) for c in su.CLOCKS]}
    soy.use_own_files()
    G["old"] = [soy.grid(c, soy.UNI, OLD_ERA, side) for c in su.CLOCKS]
    return {"grids": G, "lists": {"new": su.UNI, "ten": ten, "old": soy.UNI}}


def on_places(G: dict, f: pd.DataFrame) -> np.ndarray:
    """flags per time and list place"""
    a = np.column_stack([f.reindex(columns=G["names"][:-1], fill_value=False).reindex(G["t"].normalize(), fill_value=False).to_numpy(bool), np.zeros(len(G["t"]), bool)])
    return a[np.arange(len(a))[:, None], G["slot"]]


@lru_cache(maxsize=None)
def skips(book: str, top: float = TOP) -> list:
    g = grids()
    f, _ = flags(closes(book), g["lists"][book], top)
    return [on_places(G, f) for G in g["grids"][book]]


def points(G: dict, skip: np.ndarray | None = None, y: np.ndarray | None = None, busy: np.ndarray | None = None) -> np.ndarray:
    """points of the wallet earned by the shorts opened at each time; y and busy per list place if given"""
    n, row = len(G["t"]), np.arange(len(G["t"]))[:, None]
    q = G["sig"][row, G["slot"]] & G["live"][row, G["slot"]]
    if skip is not None:
        q = q & ~skip
    pick, B, Y = np.zeros(G["sig"].shape, bool), G["busy"], G["y"]
    pick[row, G["slot"]] = q
    if y is not None:
        B, Y = np.ones_like(B), np.zeros_like(Y)
        B[row, G["slot"]], Y[row, G["slot"]] = np.maximum(busy, 1), y
    assert len(pick) == n
    return 9 * np.where(su._take(pick, B), Y, 0).sum(axis=1) / G["books"]


def by_era(book: str, S: list | None = None, fake: list | None = None) -> dict:
    """%/yr (totals for 2022 and autumn 2026), mean of the four clocks"""
    G, out = grids()["grids"][book], {}
    P = [points(g, None if S is None else S[i], *(fake[i] if fake else ())) for i, g in enumerate(G)]
    for e in dict.fromkeys(G[0]["era"]):
        out[e] = sum(float(p[g["era"] == e].sum()) for p, g in zip(P, G)) / 4 / YEARS[e]
    return out


def moved(G: list, S: list, rng) -> list:
    """skips moved by whole days inside each period"""
    out = [s.copy() for s in S]
    for e in dict.fromkeys(G[0]["era"]):
        days = int((G[0]["era"] == e).sum()) // 6
        k = int(rng.integers(max(5, days // 20), days - max(5, days // 20)))
        for i, g in enumerate(G):
            w = np.flatnonzero(g["era"] == e)
            out[i][w] = S[i][np.roll(w, 6 * k)]
    return out


def handed(G: list, S: list, rng) -> list:
    """skips handed to other list places, drawn anew each month"""
    out, M = [s.copy() for s in S], [g["t"].year.to_numpy() * 12 + g["t"].month.to_numpy() for g in G]
    for m in np.unique(M[0]):
        used = np.flatnonzero(G[0]["slot"][np.argmax(M[0] == m)] < len(G[0]["names"]) - 1)
        p = rng.permutation(used)
        for i in range(len(G)):
            w = np.flatnonzero(M[i] == m)
            out[i][np.ix_(w, used)] = S[i][np.ix_(w, p)]
    return out


@lru_cache(maxsize=None)
def copies(n: int) -> dict:
    g = grids()["grids"]
    return {(k, b): [(moved if k == "moved" else handed)(g[b], skips(b), np.random.default_rng([128, i, k == "moved", b == "old"])) for i in range(n)] for k in ("moved", "handed") for b in ("new", "old")}


def pooled(x: dict) -> float:
    return sum(x[e] * YEARS[e] for e in JUDGED) / sum(YEARS[e] for e in JUDGED)


def judge(n: int, fake: dict | None = None) -> dict:
    """the rule; fake: made-up outcomes per book and clock"""
    F = fake or {}
    run = lambda S: {**by_era("new", S and S["new"], F.get("new")), **by_era("old", S and S["old"], F.get("old"))}  # noqa: E731
    base, with_ = run(None), run({b: skips(b) for b in ("new", "old")})
    gain = {e: with_[e] - base[e] for e in YEARS}
    C, beat, mid = copies(n), {}, {}
    for k in ("moved", "handed"):
        g = [(lambda x: {e: x[e] - base[e] for e in YEARS})(run({b: C[k, b][i] for b in ("new", "old")})) for i in range(n)]
        beat[k] = {**{e: round(100 * float(np.mean([v[e] < gain[e] for v in g])), 1) for e in YEARS}, "together": round(100 * float(np.mean([pooled(v) < pooled(gain) for v in g])), 1)}
        mid[k] = {e: round(float(np.median([v[e] for v in g])), 2) for e in YEARS}
    a = min(gain[e] for e in JUDGED) > 0
    b, c = (min(beat[k][w] for k in beat) >= 90 for w in ("together", "2020-21"))
    r2 = lambda d: {e: round(v, 2) for e, v in d.items()}  # noqa: E731
    return {"verdict": "KEPT_STRONG" if a and b and c else "KEPT" if a and b else "DROPPED", "without": r2(base), "with": r2(with_), "gain": r2(gain), "gain_together": round(pooled(gain), 2),
            "copies_beaten_pct": beat, "median_gain_of_copies": mid}


# ---------------------------------------------------------------------------------------------------- checks

def _fake(seed: int, worse: float) -> dict:
    """outcomes moved in time against signals and filter, all list places together; worse: taken off flagged shorts"""
    out = {}
    for b in ("new", "old"):
        rng, G, S = np.random.default_rng([seed, b == "old"]), grids()["grids"][b], skips(b)
        k = {e: int(rng.integers(30, int((G[0]["era"] == e).sum()) // 6 - 30)) if (G[0]["era"] == e).sum() > 600 else 20 for e in dict.fromkeys(G[0]["era"])}
        out[b] = []
        for g, s in zip(G, S):
            row = np.arange(len(g["t"]))[:, None]
            y, z = g["y"][row, g["slot"]], g["busy"][row, g["slot"]]
            y2, z2 = y.copy(), z.copy()
            for e, d in k.items():
                w = np.flatnonzero(g["era"] == e)
                y2[w], z2[w] = y[np.roll(w, 6 * d)], z[np.roll(w, 6 * d)]
            out[b].append((y2 - worse * s, z2))
    return out


def check() -> int:
    base = {**by_era("new"), **by_era("old")}
    want = {**json.loads((su.OUT / "verdict.json").read_text())["net"], "2020-21": json.loads((soy.OUT / "verdict.json").read_text())["net"]["both"]}
    r: dict = {"without_filter": {e: [round(base[e], 2), want[e]] for e in YEARS}}
    gap = max(abs(base[e] - want[e]) for e in YEARS)
    later = n = 0
    r["listed_coin_days_with_reading_pct"], r["flagged_share"], r["share_of_signals_flagged"] = {}, {}, {}
    for b in ("new", "ten", "old"):
        C, U = closes(b), grids()["lists"][b]
        f, v = flags(C, U)
        for d in ("2020-09-10", "2021-05-20", "2021-11-03") if b == "old" else ("2022-05-10", "2024-03-15", "2026-01-20"):
            t = pd.Timestamp(d)
            g, _ = flags(C[C.index < t], {d[:7]: U[d[:7]]})
            n += len(U[d[:7]])
            later += int((f.loc[t, U[d[:7]]] != g.loc[t, U[d[:7]]]).sum())
        days = [(v.loc[(v.index >= m) & (v.index < pd.Timestamp(m) + pd.offsets.MonthBegin(1)) & (v.index < "2026-11-25"), c].notna().to_numpy().ravel()) for m, c in U.items()]
        r["listed_coin_days_with_reading_pct"][b] = round(100 * float(np.concatenate(days).mean()), 2)
        G, s = grids()["grids"][b][0], skips(b)[0]
        q = G["sig"][np.arange(len(G["t"]))[:, None], G["slot"]]
        r["flagged_share"][b] = {e: round(float(s[G["era"] == e].mean()), 3) for e in dict.fromkeys(G["era"])}
        r["share_of_signals_flagged"][b] = {e: round(float(s[G["era"] == e][q[G["era"] == e]].mean()), 3) for e in dict.fromkeys(G["era"])}
    r["flags_compared"], r["flags_using_later_data"] = n, later
    r["kept_of_30"] = {}
    for w in (0, .007, .015):
        r["kept_of_30"][str(w)] = sum(judge(50, _fake(k, w))["verdict"] != "DROPPED" for k in range(30))
        print(w, r["kept_of_30"][str(w)], flush=True)
    r["resolved"] = r["kept_of_30"]["0.015"] >= 15
    r["pass"] = bool(gap <= .02 and later == 0 and n > 150 and min(r["listed_coin_days_with_reading_pct"][b] for b in ("new", "old")) >= 99 and r["kept_of_30"]["0"] <= 3)
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0 if r["pass"] else 1


# ---------------------------------------------------------------------------------------------------- verdict

def _trades(book: str, on: bool) -> pd.DataFrame:
    out = []
    for i, g in enumerate(grids()["grids"][book]):
        s = skips(book)[i]
        q = dict(g)
        if on:
            sig, row = g["sig"].copy(), np.arange(len(g["t"]))[:, None]
            sig[row, g["slot"]] &= ~s
            q["sig"] = sig
        d = soy.table(q)
        out.append(d.assign(clock=i, flag=s[g["t"].get_indexer(d.open), d.place]))
    return pd.concat(out, ignore_index=True)


def verdict() -> int:
    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    from research.cash_hurdle.cash import add_floor
    r = {"basis": "%/yr of a 10,000 wallet, 900 a short (totals for 2022 and 2026-09-07 to 11-25); mean of the ten-coin panels and four clocks; costs as 117", **judge(N_PL)}
    if r["verdict"] == "DROPPED" and not ins["resolved"]:
        r["verdict"] = "UNRESOLVED"
    r["cash_floor_with"] = add_floor({e: r["with"][e] for e in ("early", "late")}, basis=r["basis"])
    r["ten_coins_of_117"] = {"without": by_era("ten"), "with": by_era("ten", skips("ten"))}
    r["other_lines"] = {t: {**by_era("new", skips("new", t)), **by_era("old", skips("old", t))} for t in (.1, .3)}
    r["books"] = {}
    for on in (False, True):
        d = pd.concat([_trades("new", on), _trades("old", on)], ignore_index=True)
        x = {}
        for e, g in d.groupby("era"):
            q = g.sort_values("close")
            eq = np.r_[0, (q.pct / 4).cumsum()]
            x[e] = {"trades_per_clock": len(g) // 4, "mean_pct": round(100 * float(g.y.mean()), 3), "stopped_share": round(float((g.why == 1).mean()), 3), "drawdown_pts": round(float((np.maximum.accumulate(eq) - eq).max()), 1),
                    "by_clock": (g.groupby("clock").pct.sum() / YEARS[e]).round(1).tolist(), "at_15bp_per_side": round(float((g.pct - 9 * .0014 / g.books).sum()) / 4 / YEARS[e], 2)}
            if not on:
                x[e]["flagged"], x[e]["not_flagged"] = ({"trades_per_clock": len(k) // 4, "mean_pct": round(100 * float(k.y.mean()), 3), "stopped_share": round(float((k.why == 1).mean()), 3)} for k in (g[g.flag], g[~g.flag]))
        r["books"]["with" if on else "without"] = x
    (OUT / "verdict.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
