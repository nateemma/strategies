"""130 holding volatile coins longer before selling, replay on the Kraken book (research/hold_longer/preregistration.json). CPU.

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -m research.hold_longer.hl check|verdict
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

from NNNC_LongShort_Calm import calm_days
from research.book_history import bh
from research.exit_bound import xb
from research.kraken_mx import mx
from research.venue_kraken.tiers import SPREAD, YEARS
from research.vol_tilt import vt

OUT = Path(__file__).resolve().parent / "out"
ARMS, SEEDS, H, ERAS = ("LATER", "TRAIL"), (1, 2), ("early", "late"), ("y22", "early", "late", "f15")
SELLS = ("take_profit", "roi", "unclog_12h", "unclog_1d", "max_hold")
SKIP, TRAIL, MAXMIN, SLIP, WALLET, N = 0.2, 0.05, {"LATER": 1440, "TRAIL": 4320}, 0.0010, 10000.0, 200
DAY, PLANT = pd.Timedelta("1D"), (0.0, .01, .02, .04)


# ------------------------------------------------------------------------------------------------ volatile days

def closes(cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """Kraken daily closes of the ten coins, by opening day"""
    out = {}
    for p in bh.PAIRS:
        d = bars(p)
        s = pd.Series(d.close.to_numpy(), pd.DatetimeIndex(d.date).tz_convert("UTC").tz_localize(None))
        s = s if cut is None else s[s.index < cut]
        out[p] = s.groupby(s.index.normalize()).last()
    c = pd.DataFrame(out)
    return c[c.index > c.index[0]]                      # the first day is not complete


def volatile(c: pd.DataFrame) -> pd.DataFrame:
    """by UTC day and coin: 7-day volatility above 129's monthly line; a day without a reading is not volatile"""
    full = c.reindex(pd.date_range(c.index[0], c.index[-1], freq=DAY))
    has = np.log(full).diff().rolling(7, min_periods=5).std().shift(1, freq=DAY).notna()
    line = calm_days(c, SKIP)
    return has & ~line & (line.index >= c.index[0] + 180 * DAY)[:, None]


@lru_cache(None)
def bars(p: str) -> pd.DataFrame:
    return pd.read_feather(bh.DATA / "kraken_f15" / f"{p}_USDT-1m.feather", columns=["date", "open", "high", "low", "close"])


# ------------------------------------------------------------------------------------------------ trades

@nb.njit
def _later(o, h, l, c, i, px, n, trail):
    """sale minute and price when the sale at index i (price px) is put off by up to n minutes"""
    top, end = px, min(i + n, len(c)) - 1
    for k in range(i, end + 1):
        if trail > 0:
            s = top * (1 - trail)
            if l[k] <= s:
                return k, min(s, o[k])
            top = max(top, h[k])
    return end, c[end]


@lru_cache(None)
def book(seed: int) -> pd.DataFrame:
    """104's trades of all periods in order, with the two later sales of each sale that may be put off"""
    with vt.vs.use("VT"):
        t = pd.concat([xb._net(mx.BOOK[p].format(s=seed)).assign(period=p) for p in ("y22", "wf", "f15")], ignore_index=True)
    t["half"] = np.where(t.period == "wf", t.era, t.period)
    t["fold"] = t.period + t.fold_id
    t["coin"] = t.pair.str.split("/").str[0]
    t = t.sort_values(["open_date", "pair"]).reset_index(drop=True)
    for c in ("open_date", "close_date"):
        t[c] = pd.DatetimeIndex(t[c]).tz_convert("UTC").tz_localize(None).as_unit("ns")
    t["may"] = t.exit_reason.isin(SELLS)
    for a in ARMS:
        t[f"{a}_end"], t[f"{a}_ret"] = t.close_date, 0.0
    t["near"] = np.nan
    for p, g in t.groupby("coin"):
        d = bars(p)
        at = pd.DatetimeIndex(d.date).tz_convert("UTC").tz_localize(None).as_unit("ns")
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        for j, r in g[g.may].iterrows():
            i = at.searchsorted(r.close_date + pd.Timedelta("1min"))
            t.at[j, "near"] = c[min(i, len(c)) - 1] / r.close_rate - 1
            if i >= len(c):
                continue
            for a in ARMS:
                k, x = _later(o, h, l, c, i, r.close_rate, MAXMIN[a], TRAIL if a == "TRAIL" else 0.0)
                t.at[j, f"{a}_end"], t.at[j, f"{a}_ret"] = at[k] + pd.Timedelta("1min"), x / r.close_rate - 1
    old = np.where(t.exit_maker, t.f_maker, t.f_taker + SPREAD)
    t["size"] = t.close_rate / t.open_rate
    t["leg"] = t.f_taker + SLIP - old                    # extra cost of the later sale, share of the stake
    return t


@lru_cache(None)
def arrays(seed: int) -> dict:
    t = book(seed)
    op, cl = (t[c].astype("int64").to_numpy() for c in ("open_date", "close_date"))
    s = t.stake.to_numpy(float)
    used = np.array([s[(op <= x) & (cl > x)].sum() for x in op])
    return {"op": op, "cl": cl, "s": s, "net": t.net.to_numpy(float), "coin": pd.factorize(t.coin, sort=True)[0], "cap": np.maximum(WALLET, used), "may": t.may.to_numpy(),
            **{a: (t[f"{a}_end"].astype("int64").to_numpy(), t[f"{a}_ret"].to_numpy(float)) for a in ARMS}, "size": t["size"].to_numpy(float), "leg": t.leg.to_numpy(float)}


@nb.njit
def _run(op, cl, s, net, coin, cap, hold, end2, gain):
    """profit per trade when the sales in `hold` are put off: the coin's next trades wait, new trades get only the cash that is free"""
    n = len(op)
    out, share, busy, end = np.zeros(n), np.zeros(n), np.zeros(coin.max() + 1, np.int64), np.zeros(n, np.int64)
    lo = 0
    for i in range(n):
        if op[i] < busy[coin[i]]:
            continue
        used = 0.0
        while lo < i and end[lo] <= op[i]:
            lo += 1
        for k in range(lo, i):
            if end[k] > op[i]:
                used += s[k] * share[k]
        share[i] = min(1.0, max(0.0, (cap[i] - used) / s[i])) if s[i] > 0 else 1.0
        end[i] = end2[i] if hold[i] else cl[i]
        if hold[i]:
            busy[coin[i]] = end[i]
        out[i] = share[i] * (net[i] + (s[i] * gain[i] if hold[i] else 0.0))
    return out, share, end


def run(seed: int, arm: str, hold: np.ndarray, ret: np.ndarray | None = None) -> tuple:
    A = arrays(seed)
    end, r = A[arm]
    r = r if ret is None else ret
    return _run(A["op"], A["cl"], A["s"], A["net"], A["coin"], A["cap"], hold & A["may"], end, A["size"] * r - A["leg"])


def points(seed: int, x: np.ndarray) -> np.ndarray:
    """% of 10,000: 2022 total, early and late per year, autumn 2026 total"""
    h = book(seed).half.to_numpy()
    return np.array([100 * x[h == e].sum() / WALLET / YEARS.get(e, 1.0) for e in ERAS])


def fall(seed: int, x: np.ndarray, end: np.ndarray, era: str) -> float:
    w = book(seed).half.to_numpy() == era
    e = WALLET + np.r_[0, x[w][np.argsort(end[w], kind="stable")].cumsum()]
    return float(100 * (1 - e / np.maximum.accumulate(e)).max())


# ------------------------------------------------------------------------------------------------ holds and copies

@lru_cache(None)
def grid() -> pd.DataFrame:
    return volatile(closes())


def flags(seed: int, V: pd.DataFrame) -> np.ndarray:
    t = book(seed)
    return V.to_numpy()[V.index.get_indexer(t.close_date.dt.normalize()), V.columns.get_indexer(t.coin)]


@lru_cache(None)
def copies(kind: str) -> dict:
    """{seed: N x trades}: the same number of holds handed to other sales of the fold, or volatile days moved in time inside each half"""
    out, V = {s: [] for s in SEEDS}, grid()
    for i in range(N):
        W = V
        if kind == "moved":
            rng, a = np.random.default_rng([130, i]), V.to_numpy().copy()
            for lo, hi in (("2022-01-01", "2022-12-31"), ("2023-01-01", "2024-12-20"), ("2024-12-21", "2026-09-06"), ("2026-09-07", "2026-12-06")):
                w = np.flatnonzero((V.index >= lo) & (V.index <= hi))
                a[w] = np.roll(a[w], int(rng.integers(7, len(w) - 7)), axis=0)
            W = pd.DataFrame(a, V.index, V.columns)
        for s in SEEDS:
            f = flags(s, W)
            if kind == "handed":
                t, rng = book(s), np.random.default_rng([131, i, s])
                f = f.copy()
                for ix in t[t.may].groupby("fold").groups.values():
                    f[ix] = f[rng.permutation(ix)]
            out[s].append(f)
    return {s: np.array(x) for s, x in out.items()}


def gains(arm: str, F: dict, R: dict | None = None) -> np.ndarray:
    """gain over the unchanged book per seed and period; F: {seed: holds}"""
    return np.array([points(s, run(s, arm, F[s], None if R is None else R[s])[0]) - points(s, run(s, arm, np.zeros(len(F[s]), bool))[0]) for s in SEEDS])


def without_best(arm: str, F: dict, R: dict | None, n: int = 5) -> np.ndarray:
    """the gain when nothing is put off on the n days (over the half) that gained most; mean of the seeds"""
    out = []
    for s in SEEDS:
        t, f = book(s), F[s].copy()
        d = pd.Series(run(s, arm, f, None if R is None else R[s])[0] - run(s, arm, np.zeros(len(f), bool))[0])
        day = t.close_date.dt.normalize()
        for e in H:
            w = ((t.half == e) & f & t.may).to_numpy()
            best = d[w].groupby(day[w]).sum().nlargest(n).index
            f[w & day.isin(best).to_numpy()] = False
        out.append(gains(arm, {k: f if k == s else F[k] for k in SEEDS}, R)[SEEDS.index(s)])
    return np.mean(out, axis=0)


def judge(arm: str, R: dict | None = None) -> dict:
    F = {s: flags(s, grid()) for s in SEEDS}
    g = gains(arm, F, R)
    m = g.mean(axis=0)
    beat = {}
    for kind in ("handed", "moved"):
        C = copies(kind)
        z = np.array([gains(arm, {s: C[s][i] for s in SEEDS}, R).mean(axis=0) for i in range(N)])
        beat[kind] = {"both_halves": 100 * float((z[:, 1] + z[:, 2] < m[1] + m[2]).mean()), **{e: 100 * float((z[:, k] < m[k]).mean()) for k, e in enumerate(ERAS)},
                      "median_gain": dict(zip(ERAS, np.median(z, axis=0).round(2).tolist()))}
    wb = without_best(arm, F, R)
    r = {"worth it": bool((m[1:3] >= 1).all()), "both seeds": bool((g[:, 1:3] > 0).all()), "not a few days": bool((wb[1:3] > 0).all()), "copies": all(b["both_halves"] >= 90 for b in beat.values())}
    return {"gain": dict(zip(ERAS, m.round(2).tolist())), "gain_by_seed": {s: dict(zip(ERAS, x.round(2).tolist())) for s, x in zip(SEEDS, g)},
            "without_best_5_days_of_each_half": dict(zip(H, wb[1:3].round(2).tolist())), "copies_beaten_pct": beat, "rules": r}


# ------------------------------------------------------------------------------------------------ check and verdict

def _fake(arm: str, k: int, plant: float) -> bool:
    """later returns shuffled among the sales of a fold (the pairs of returns and volatile coins are broken); plant: added on volatile coins"""
    R = {}
    for s in SEEDS:
        t, r, rng = book(s), arrays(s)[arm][1].copy(), np.random.default_rng([k, 7])
        for ix in t[t.may].groupby("fold").groups.values():
            r[ix] = r[np.asarray(ix)[rng.permutation(len(ix))]]
            r[ix] -= r[ix].mean()
        R[s] = r + plant * flags(s, grid())
    return all(judge(arm, R)["rules"].values())


def _job(a: tuple) -> tuple:
    return a, _fake(*a)


def check() -> int:
    r, ok = {}, True
    c = closes()
    V = volatile(c)
    bad = 0
    for d in pd.DatetimeIndex(np.random.default_rng(1).choice(pd.date_range("2022-01-02", "2026-12-06"), 15, replace=False)):
        bad += int((volatile(closes(d)).loc[d] != V.loc[d]).sum())
    r["volatile_days_using_later_data"] = bad
    r["volatile_share_of_coin_days"] = {str(y): round(float(g.to_numpy().mean()), 3) for y, g in V[V.index >= "2022-01-01"].groupby(V.index[V.index >= "2022-01-01"].year)}
    ok &= bad == 0
    for s in SEEDS:
        t, none = book(s), np.zeros(len(book(s)), bool)
        x, share, _ = run(s, "LATER", none)
        f = flags(s, V)
        q = {"trades": len(t), "unchanged_book_differs_usd": round(float(np.abs(x - t.net).max()), 6), "may_wait": int(t.may.sum()),
             "volatile_and_may_wait": {e: int((t.may & f & (t.half == e)).sum()) for e in ERAS},
             "sale_price_off_the_candle_median_bp": round(1e4 * float(t.near.abs().median()), 1), "off_by_over_1_pct": round(float((t.near.abs() > .01).mean()), 4)}
        for a in ARMS:
            y, sh, end = run(s, a, f)
            A, done = arrays(s), sh > 0
            most = max(float(((A["op"] <= z) & (end > z) & done) @ (A["s"] * sh)) - k for z, k in zip(A["op"][done], A["cap"][done]))
            q[a] = {"dropped": int((sh == 0).sum()), "cut_for_cash": int(((sh > 0) & (sh < 1)).sum()), "most_above_the_wallet_usd": round(most, 4), "last_sale": str(pd.Timestamp(end.max())),
                    "hours_held_longer_median": round(float(np.median((end - A["cl"])[f & t.may.to_numpy() & done]) / 3.6e12), 1)}
            ok &= most < .01 and pd.Timestamp(end.max()) <= pd.Timestamp("2026-12-07")
        ok &= q["unchanged_book_differs_usd"] < 1e-6 and min(q["volatile_and_may_wait"][e] for e in H) >= 40 and q["off_by_over_1_pct"] < .05
        r[f"seed_{s}"] = q
    print(json.dumps(r, indent=1), flush=True)
    if ok:
        jobs = [(a, k, p) for a in ARMS for p in PLANT for k in range(60)]
        with ProcessPoolExecutor(7) as ex:
            won = [(a, w) for a, w in ex.map(_job, jobs)]
        r["passes_in_60_shuffles"] = {a: {f"{100 * p:g} % planted": sum(w for (b, _, q), w in won if b == a and q == p) for p in PLANT} for a in ARMS}
        r["smallest_planted_size_found"] = {a: next((k for k, n in v.items() if n >= 30), None) for a, v in r["passes_in_60_shuffles"].items()}     # amendment 1
        ok = all(v["0 % planted"] <= 6 for v in r["passes_in_60_shuffles"].values()) and all(r["smallest_planted_size_found"].values())
    r["pass"] = bool(ok)
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0 if ok else 1


def verdict() -> int:
    from research.cash_hurdle.cash import add_floor
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: check failed -- no result read")
        return 1
    V = grid()
    res: dict = {"basis": "% of 10,000: 2022 and f15 total, early and late per year; mean of two seeds; replay on 104's recorded trades", "arms": {}}
    none = {s: np.zeros(len(book(s)), bool) for s in SEEDS}
    base = np.mean([points(s, run(s, "LATER", none[s])[0]) for s in SEEDS], axis=0)
    res["book"] = dict(zip(ERAS, base.round(2).tolist()))
    for a in ARMS:
        j, F = judge(a), {s: flags(s, V) for s in SEEDS}
        net = base + np.array([j["gain"][e] for e in ERAS])
        falls = {e: round(max(fall(s, *(run(s, a, F[s])[i] for i in (0, 2)), e) for s in SEEDS), 2) for e in ERAS}
        j["net"], j["largest_fall"] = dict(zip(ERAS, net.round(2).tolist())), falls
        j["rules"]["risk"] = bool(net[0] >= -15 and max(falls.values()) <= 25)
        j["cash_floor"] = add_floor({"early": j["net"]["early"], "late": j["net"]["late"]}, basis=a)
        rows = []
        for s in SEEDS:
            t, (x, sh, end) = book(s), run(s, a, F[s])
            rows.append(t.assign(f=F[s], new=x, sh=sh, hrs=(end - arrays(s)["cl"]) / 3.6e12, ret=t[f"{a}_ret"]))
        d = pd.concat(rows)
        w = d[d.may & d.f & (d.sh > 0)]
        j["put_off_sales"] = {e: {"n_per_seed": round(len(g) / 2), "mean_later_price_change_pct": round(100 * float(g.ret.mean()), 2), "median_pct": round(100 * float(g.ret.median()), 2), "share_better_pct": round(100 * float((g.ret > 0).mean()), 1),
                                  "median_hours": round(float(g.hrs.median()), 1)} for e, g in w.groupby("half")}
        j["trades_given_up"] = {e: {"n_per_seed": round(len(g) / 2), "their_profit_points": round(100 * float((g.net * (1 - g.sh)).sum()) / 2 / WALLET / YEARS.get(e, 1.0), 2)} for e, g in d[d.sh < 1].groupby("half")}
        allof = {s: book(s).may.to_numpy() for s in SEEDS}
        j["reported_hold_every_sale"] = dict(zip(ERAS, gains(a, allof).mean(axis=0).round(2).tolist()))
        j["reported_hold_only_calm_coins"] = dict(zip(ERAS, gains(a, {s: allof[s] & ~F[s] for s in SEEDS}).mean(axis=0).round(2).tolist()))
        j["verdict"] = "GO" if all(j["rules"].values()) else "NO_GO"
        res["arms"][a] = j
    res["verdict"] = "GO" if any(j["verdict"] == "GO" for j in res["arms"].values()) else "NO_GO"
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
