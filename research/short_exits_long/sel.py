"""121 a short signal as the exit of an open long (research/short_exits_long/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_exits_long.sel check|verdict
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.short_side import ss
from research.short_unseen import su

OUT = Path(__file__).resolve().parent / "out"
RO, SEEDS, ERAS, H = ss.RO, (1, 2), ("y22", "early", "late"), ("early", "late")
BAR, N_PL = np.timedelta64(15, "m"), 200
KNOWN = {"alone": (49.3, 25.4, 7.5), "waits": (22.3, 22.5, 2.1)}


@lru_cache(maxsize=None)
def spot(s: str) -> pd.Series:
    d = pd.read_feather(ss.D.OUT_DIR / f"{s}_USDT-15m.feather")
    return pd.Series(d.open.to_numpy(float), pd.to_datetime(d.date, utc=True).dt.tz_localize(None).astype("datetime64[ns]"))


@lru_cache(maxsize=None)
def longs(seed: int) -> pd.DataFrame:
    out = []
    for p in ("wf", "y22"):
        t = RO.M1.trades(RO.B.rid("he2s25", p, seed))
        o, z = (pd.to_datetime(t[c], utc=True).dt.tz_localize(None).astype("datetime64[ns]") for c in ("open_date", "close_date"))
        out.append(pd.DataFrame({"coin": t.pair.str.split("/").str[0], "o": o, "z": z, "era": t.era if p == "wf" else "y22", "rate": t.open_rate, "last": t.close_rate,
                                 "stake": t.stake_amount.astype(float), "maker": t.entry_first_bar.astype(bool), "net": RO.net_global(t, True).astype(float)}))
    return pd.concat(out).sort_values(["coin", "o"], ignore_index=True)


def closed_at(L: pd.DataFrame, px, maker_exit=False) -> np.ndarray:
    """net of these longs if sold at px"""
    legs = 2 - L.maker.to_numpy(int) - int(maker_exit)
    return L.stake.to_numpy() * (np.asarray(px) / L.rate.to_numpy() - 1 - 2 * RO.FEE["base"] - RO.SPREAD["base"] * legs)


def signals(clock: int, coin: str) -> pd.DataFrame:
    G = su.grid(clock, True)
    j = G["names"].index(coin)
    return pd.DataFrame({"sig": G["sig"][:, j] & G["live"][:, j], "y": G["y"][:, j], "close": pd.to_datetime(G["close"][:, j]), "era": G["era"]}, G["t"])


def first_signal(L: pd.DataFrame, clock: int, fresh: bool = False) -> pd.Series:
    """time of the check that closes each long, or NaT"""
    out = pd.Series(pd.NaT, L.index, dtype="datetime64[ns]")
    for c, g in L.groupby("coin"):
        S = signals(clock, c)
        t, on = S.index.to_numpy("datetime64[ns]"), S.sig.to_numpy()
        hit = t[on]
        k = hit.searchsorted(g.o.to_numpy(), "right")
        x = np.where(k < len(hit), hit[np.minimum(k, len(hit) - 1)], np.datetime64("NaT"))
        ok = x < g.z.to_numpy()
        if fresh:
            ok &= ~on[np.clip(t.searchsorted(g.o.to_numpy(), "right") - 1, 0, None)]
        out[g.index] = np.where(ok, x, np.datetime64("NaT"))
    return out


def price_at(L: pd.DataFrame, t) -> np.ndarray:
    t, px = pd.Series(np.asarray(t), L.index), np.full(len(L), np.nan)
    for c, i in L.groupby("coin").indices.items():
        px[i] = spot(c).reindex(t.iloc[i]).to_numpy()
    return px


def with_exit(L: pd.DataFrame, clock: int, fresh: bool = False, extra: float = 0) -> pd.DataFrame:
    x = first_signal(L, clock, fresh)
    w = x.notna().to_numpy()
    n, z = L.net.to_numpy().copy(), L.z.to_numpy().copy()
    n[w] = closed_at(L[w], price_at(L[w], x[w])) - extra * L.stake.to_numpy()[w]
    z[w] = x[w].to_numpy()
    return L.assign(net=n, z=z, cut=w, kept=L.net)


def both(L: pd.DataFrame, clock: int, flip: bool, skip_longs: bool = True, use_longs: bool = True) -> pd.DataFrame:
    """one open trade per coin, in time order: rows of (side, era, close time, net dollars)"""
    rows = []
    for c in ss.SYMS:
        g, S = L[L.coin == c] if use_longs else L[:0], signals(clock, c)
        S = S[S.sig]
        ev = sorted([(o, 0, i) for i, o in enumerate(g.o)] + [(t, 1, i) for i, t in enumerate(S.index)])      # a long opening on the same bar goes first
        held, cur = pd.Timestamp(0), None                                                                       # short held up to and including this bar; open long
        for t, kind, i in ev:
            if cur is not None and g.z.iloc[cur] <= t:
                rows.append(("long", g.era.iloc[cur], g.z.iloc[cur], g.net.iloc[cur]))
                cur = None
            if kind == 0:
                if t.floor("15min") > held or not skip_longs:
                    if cur is not None:
                        rows.append(("long", g.era.iloc[cur], g.z.iloc[cur], g.net.iloc[cur]))
                    cur = i
                continue
            if t <= held:
                continue
            if cur is not None:
                if not flip or g.o.iloc[cur] >= t:
                    continue
                q = g.iloc[[cur]]
                rows.append(("long", q.era.iloc[0], t, closed_at(q, price_at(q, [t.to_datetime64()]))[0]))
                cur = None
            rows.append(("short", S.era.iloc[i], S.close.iloc[i], 900 * S.y.iloc[i]))
            held = S.close.iloc[i]
        if cur is not None:
            rows.append(("long", g.era.iloc[cur], g.z.iloc[cur], g.net.iloc[cur]))
    return pd.DataFrame(rows, columns=["side", "era", "z", "net"])


def yr(d: pd.DataFrame, books: int = 1) -> dict:
    return {e: round(float(d.net[d.era == e].sum()) / 100 / su.ERA[e][2] / books, 2) for e in ERAS}


def drawdown(d: pd.DataFrame, books: int) -> dict:
    out = {}
    for k, es in (("y22", ["y22"]), ("2022_to_late", list(ERAS))):
        q = d[d.era.isin(es)].sort_values("z").net.cumsum().to_numpy() / 100 / books
        q = np.r_[0, q]
        out[k] = round(float((np.maximum.accumulate(q) - q).max()), 1)
    return out


def check() -> int:
    out: dict = {}
    L = longs(1)
    for k, a in (("alone", {"use_longs": False}), ("waits", {"skip_longs": False})):
        d = pd.concat([both(L, c, False, **a) for c in su.CLOCKS])
        out[k] = yr(d[d.side == "short"], 4)
    out["largest_difference"] = round(max(abs(out[k][e] - v) for k in KNOWN for e, v in zip(ERAS, KNOWN[k])), 3)
    gap, miss, fut, n = [], 0, [], {}
    for s in SEEDS:
        L = longs(s)
        a, b = (closed_at(L, L["last"], m) for m in (False, True))
        gap.append(float((np.minimum(abs(a - L.net), abs(b - L.net)) / L.stake).max() * 1e4))
        for c in su.CLOCKS:
            x = first_signal(L, c)
            w = x.notna()
            p = price_at(L[w], x[w])
            miss += int(np.isnan(p).sum())
            for s2, i in L[w].groupby("coin").indices.items():
                f = su.raw(s2)[0].open.reindex(x[w].iloc[i]).to_numpy()
                fut += abs(p[i] / f - 1).tolist()
            for e, v in L.era[w].value_counts().items():
                n[f"{e}_seed{s}_clock{c}"] = int(v)
    out |= {"long_rebuild_worst_bp": round(max(gap), 2), "missing_spot_bars": miss, "median_spot_futures_gap_pct": round(100 * float(np.median(fut)), 3), "longs_closed": n}
    out["pass"] = bool(out["largest_difference"] <= .1 and max(gap) <= 5 and miss == 0 and out["median_spot_futures_gap_pct"] <= .2 and len(n) == 24 and min(n.values()) >= 30)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


def random_closes(L: pd.DataFrame, X: pd.DataFrame, rng, near: bool) -> dict:
    """gain per period from closing other longs of the same period at the same ages (N_PL draws)"""
    out = {}
    for e in ERAS:
        A = L[L.era == e]
        cut = np.flatnonzero(X.cut[A.index].to_numpy())
        o, z, net = A.o.to_numpy(), A.z.to_numpy(), A.net.to_numpy()
        age = X.z[A.index].to_numpy()[cut] - o[cut]
        k = np.argsort(-age)
        cut, age = cut[k], age[k]
        D, P = np.full((len(cut), len(A)), np.nan), np.full((len(cut), len(A)), np.nan)
        for i, a in enumerate(age):
            t = (o + a).astype("datetime64[ns]")
            t = pd.DatetimeIndex(t).floor("15min").to_numpy()
            w = (o + a < z) & (t > o)
            px = price_at(A[w], t[w])
            D[i, w], P[i, w] = closed_at(A[w], px) - net[w], px / A.rate.to_numpy()[w] - 1
        g = []
        for _ in range(N_PL):
            free, tot = np.ones(len(A), bool), 0.0
            for i in range(len(cut)):
                ok = np.flatnonzero(np.isfinite(D[i]) & free)
                if near:
                    ok = ok[ok != cut[i]]
                    ok = ok[np.argsort(abs(P[i, ok] - P[i, cut[i]]))[:10]]
                if len(ok):
                    j = rng.choice(ok)
                    tot, free[j] = tot + D[i, j], False
            g.append(tot)
        out[e] = np.array(g) / 100 / su.ERA[e][2]
    return out


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    from research.cash_hurdle.cash import add_floor

    K = [(s, c) for s in SEEDS for c in su.CLOCKS]
    A: dict = {"long": [longs(s) for s, _ in K], "exit": [with_exit(longs(s), c) for s, c in K], "fresh": [with_exit(longs(s), c, True) for s, c in K],
               "exit_0.2pct_worse": [with_exit(longs(s), c, extra=.002) for s, c in K], "wait": [both(longs(s), c, False) for s, c in K], "flip": [both(longs(s), c, True) for s, c in K]}
    other = [su.table(su.grid(c)) for c in su.CLOCKS]
    A["apart"] = [pd.concat([longs(s)[["era", "z", "net"]], other[c][other[c].era.isin(ERAS)].assign(net=lambda d: 300 * d.y).rename(columns={"close": "z"})[["era", "z", "net"]]]) for s, c in K]
    N = {a: yr(pd.concat(v), 8) for a, v in A.items()}
    r: dict = {"basis": "%/yr of a 10,000 wallet (total for 2022), mean of two seeds and four clocks; fees, spread and short funding in", "net": N, "drawdown_pts": {a: drawdown(pd.concat(v), 8) for a, v in A.items()}}
    r["by_side"] = {a: {s: yr(pd.concat(A[a])[lambda d: d.side == s], 8) for s in ("long", "short")} for a in ("wait", "flip")}
    r["gain_by_clock"] = {n: {c: {e: round(np.mean([yr(A[a][i])[e] - yr(A[b][i])[e] for i, (_, q) in enumerate(K) if q == c]), 2) for e in ERAS} for c in su.CLOCKS} for n, a, b in (("exit", "exit", "long"), ("flip", "flip", "wait"))}
    gain = {e: N["exit"][e] - N["long"][e] for e in ERAS}
    r["exit_gain"] = {e: round(v, 2) for e, v in gain.items()}
    for n, near in (("same_age", False), ("same_age_and_loss", True)):
        g = [random_closes(longs(s), A["exit"][i], np.random.default_rng([121, s, c, near]), near) for i, (s, c) in enumerate(K)]
        q = {e: np.mean([x[e] for x in g], axis=0) for e in ERAS}
        r[n] = {e: {"beaten_pct": round(100 * float((q[e] < gain[e]).mean()), 1), "gain_10_50_90": np.quantile(q[e], [.1, .5, .9]).round(2).tolist()} for e in ERAS}
    x = pd.concat(A["exit"])
    x = x[x.cut]
    r["closed_longs"] = {e: {"a_book": round(len(g) / 8), "share_pct": round(100 * len(g) / 8 / int((longs(1).era == e).sum()), 1), "mean_result_at_close_pct": round(100 * float((g.net / g.stake).mean()), 2),
                             "mean_result_if_kept_pct": round(100 * float((g.kept / g.stake).mean()), 2), "better_kept_pct": round(100 * float((g.kept > g.net).mean()), 1),
                             "won_if_kept_pct": round(100 * float((g.kept > 0).mean()), 1), "in_profit_at_close_pct": round(100 * float((g.net > 0).mean()), 1),
                             "median_hours_open": round(float((g.z - g.o).dt.total_seconds().median() / 3600), 1)} for e, g in x.groupby("era")}
    ck = lambda n: all(sum(v[e] > 0 for v in r["gain_by_clock"][n].values()) >= 3 for e in H)  # noqa: E731
    c = {"gain_every_period": min(gain.values()) > 0, "clocks": ck("exit"), "random": min(r["same_age"][e]["beaten_pct"] for e in H) >= 90,
         "flip_beats_wait": all(N["flip"][e] > N["wait"][e] for e in ERAS), "flip_as_good_as_apart": all(N["flip"][e] >= N["apart"][e] for e in H),
         "flip_drawdown": r["drawdown_pts"]["flip"]["2022_to_late"] <= r["drawdown_pts"]["apart"]["2022_to_late"] + 2}
    r["conditions"] = c
    r["exit_verdict"] = "EXIT_HELPS" if c["gain_every_period"] and c["clocks"] and c["random"] else "EXIT_LEANS" if min(gain[e] for e in H) > 0 else "EXIT_NO"
    r["design_verdict"] = "SHARE" if all(c.values()) else "APART"
    r["cash_floor"] = {a: add_floor({e: N[a][e] for e in H}, basis=r["basis"]) for a in ("long", "exit", "wait", "flip", "apart")}
    (OUT / "verdict.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
