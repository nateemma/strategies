"""115 can good and bad shorts be told apart in advance? (research/short_model/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_model.sm check|verdict
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from research.crowded_longs import cl
from research.rv_unseen import rv
from research.short_side import ss

OUT = Path(__file__).resolve().parent / "out"
SPREAD, TOP, HELD, N_PL, H = 0.0003, 0.2, 0.2, 200, ("early", "late")
CUT = {"y22": ("2022-01-01", "2023-01-01"), "early": ("2023-01-01", "2024-12-21"), "late": ("2024-12-21", "2026-09-07"), "f15": ("2026-09-07", "2026-12-01")}
SETS = {"DAILY": ("early", "late", "f15"), "RALLY": ("y22", "early", "late", "f15")}


# ---------------------------------------------------------------------------------------------------- candidates

def _daily(C: pd.DataFrame, Q: pd.DataFrame) -> dict:
    """facts known at 00:00 of the row's day, from candles closed before it"""
    r = np.log(C).diff()
    f = {f"r{n}": np.log(C / C.shift(n)) for n in (1, 3, 7, 30, 90)}
    f |= {"v7": r.rolling(7, min_periods=5).std(), "v30": r.rolling(30, min_periods=20).std(),
          "volume": np.log(Q / Q.rolling(30, min_periods=20).mean()), "size": np.log(Q.rolling(30, min_periods=20).mean()),
          "from_high": np.log(C / C.rolling(30, min_periods=20).max()), "from_low": np.log(C / C.rolling(30, min_periods=20).min())}
    m = pd.DataFrame({"btc1": f["r1"]["BTC"], "btc7": f["r7"]["BTC"], "btc30": f["r30"]["BTC"], "btc90": f["r90"]["BTC"], "btcv30": f["v30"]["BTC"],
                      "all1": f["r1"].median(axis=1), "all7": f["r7"].median(axis=1), "all30": f["r30"].median(axis=1)})
    return {k: v.set_axis(v.index + rv.DAY) for k, v in {**f, "market": m}.items()}


@lru_cache(maxsize=None)
def daily() -> pd.DataFrame:
    """a short from 00:15 to 00:15 the next day in each of 109's 30 coins"""
    F, R, D = _daily(*rv.days()), cl.rates(), rv.market()
    u, px = json.loads(rv.UNI.read_text()), D["ex"]
    parts = []
    for d in pd.date_range("2022-01-01", "2026-11-29"):
        c = [s for s in u[d.strftime("%Y-%m")] if D["raw"].at[d, s]]
        a, b = px.loc[d, c], px.loc[d + rv.DAY, c]
        x = pd.DataFrame({k: v.loc[d].reindex(c) for k, v in F.items() if k != "market"})
        x["fund7"], x["fundz"] = R["s7"].loc[d].reindex(c), R["z"].loc[d].reindex(c)
        x = x.assign(**F["market"].loc[d])
        x["y"] = 1 - b / a + D["fund"].loc[d, c] / a - (ss.TAKER + SPREAD) * (1 + b / a)
        parts.append(x.rename_axis("coin").reset_index().assign(t=d, end=d + rv.DAY + ss.BAR))
    return pd.concat(parts, ignore_index=True)


@lru_cache(maxsize=None)
def _clock() -> tuple:
    """BTC and market facts by day, log closes, the median coin's 24-hour return"""
    lc = {s: pd.Series(np.log(ss.perp(s)[0].close), ss.perp(s)[2]) for s in ss.SYMS}
    return _daily(*rv.days())["market"], lc, pd.concat([v.diff(96) for v in lc.values()], axis=1).median(axis=1)


def facts(s: str, at: np.ndarray) -> pd.DataFrame:
    """what is known at the close of bars `at` of coin s"""
    M, lc, mkt = _clock()
    b, vol, dates, bw = ss.perp(s)
    q = pd.Series(vol * b.close, dates)
    x = pd.DataFrame({"r1h": lc[s].diff(4), "r4h": lc[s].diff(16), "r24h": lc[s].diff(96), "r7": lc[s].diff(672), "r30": lc[s].diff(2880),
                      "width": bw, "guard": b.gm, "atr": b.atr, "rvol": b.rvol, "burst": np.log(q.rolling(4).mean().clip(lower=1) / q.rolling(672).mean()),
                      "from_low": lc[s] - lc[s].rolling(672).min(), "from_high": lc[s] - lc[s].rolling(672).max(), "all24h": mkt}).iloc[at]
    x["fund7"] = ss.funding(s).rolling("7D").sum().reindex(x.index + ss.BAR, method="ffill").to_numpy()
    day = pd.DatetimeIndex(x.index + ss.BAR).normalize()
    for c in ("btc1", "btc7", "btc30", "btc90", "btcv30"):
        x[c] = M[c].reindex(day).to_numpy()
    return x.reset_index(drop=True)


@lru_cache(maxsize=None)
def rally() -> pd.DataFrame:
    """106's mirrored entries: the first signal bar of each run of wide-band rallies, 106's exits, each trade on its own"""
    params, roi = ss.exit_params(ss.TAKER)
    rows = []
    for s in ss.SYMS:
        t = ss.perp(s)
        b, _, dates, _ = t
        sig = np.flatnonzero(ss.signals(t, ss.WIDTH, "short"))
        first = sig[(np.diff(sig, prepend=-99) > 1) & (sig > 3000) & (sig + 1 < len(dates) - 2)]
        ex = ss.Exits({s: b}, {s: frozenset((sig + 1).tolist())}, {s: len(dates) - 2}, params, roi)
        E = [ex.get((s, int(i) + 1)) for i in first]
        o = b.open[first + 1]
        d = pd.DataFrame({"pair": s, "open_date": dates[first + 1], "close_date": [dates[e.idx] for e in E], "open_rate": o,
                          "close_rate": [2 * p - e.price for p, e in zip(o, E)], "stake": 1.0})
        rows.append(facts(s, first).assign(y=ss.price(d, "short").net3.to_numpy(), coin=s, t=dates[first + 1], end=pd.DatetimeIndex(d.close_date) + ss.BAR))
    return pd.concat(rows, ignore_index=True).sort_values(["t", "coin"], ignore_index=True)


def table(name: str) -> pd.DataFrame:
    x = (daily if name == "DAILY" else rally)()
    x["era"] = ""
    for e, (a, z) in CUT.items():
        x.loc[(x.t >= a) & (x.t < z), "era"] = e
    return x


# ---------------------------------------------------------------------------------------------------- model

def _cols(x: pd.DataFrame) -> list:
    return [c for c in x if c not in ("coin", "t", "end", "era", "y")]


def _fit(A: np.ndarray, y: np.ndarray, leaf: int):
    has = np.isfinite(A).sum(axis=0) >= 100                      # a fact with no history yet is left out of this fit
    A = A[:, has]
    mu, sd = np.nanmean(A, axis=0), np.nanstd(A, axis=0) + 1e-9
    z = lambda B: np.nan_to_num(np.clip((B - mu) / sd, -4, 4))  # noqa: E731
    y = np.clip(y, *np.quantile(y, [.02, .98]))
    r = Ridge(alpha=len(y) / 50).fit(z(A), y)
    g = HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, max_depth=3, min_samples_leaf=leaf, l2_regularization=10, early_stopping=False, random_state=0).fit(A, y)
    s1, s2 = r.predict(z(A)).std() + 1e-12, g.predict(A).std() + 1e-12
    return lambda B: r.predict(z(B[:, has])) / s1 + g.predict(B[:, has]) / s2


def score(name: str, x: pd.DataFrame) -> pd.DataFrame:
    """refitted every quarter on trades closed before it; picked = score above the top-20 % line of the newest fifth of that past, which the fit did not see"""
    X, y, out, leaf = x[_cols(x)].to_numpy(float), x.y.to_numpy(), [], 200 if name == "DAILY" else 50
    start = pd.Timestamp(CUT[SETS[name][0]][0])
    for q in pd.date_range(start, "2026-10-01", freq="QS"):
        te = np.flatnonzero((x.t >= q) & (x.t < q + pd.DateOffset(months=3)))
        past = np.flatnonzero(x.end < q)
        cut = x.t.iloc[past].quantile(1 - HELD)
        f = _fit(X[past[(x.end.iloc[past] < cut).to_numpy()]], y[past[(x.end.iloc[past] < cut).to_numpy()]], leaf)
        line = np.quantile(f(X[past[(x.t.iloc[past] >= cut).to_numpy()]]), 1 - TOP)
        s = f(X[te])
        out.append(pd.DataFrame({"score": s, "pick": s > line, "q": q}, index=te))
    return x.join(pd.concat(out), how="inner").reset_index(drop=True)


def _rank(z: pd.DataFrame, c: str = "score") -> float:
    return float(z.groupby("q")[[c, "y"]].apply(lambda g: g[c].corr(g.y, method="spearman") if len(g) > 20 else np.nan).mean())


def judge(name: str, z: pd.DataFrame) -> dict:
    out = {}
    for e in SETS[name]:
        g = z[z.era == e]
        y, k, n = g.y.to_numpy(), g.pick.to_numpy(), len(g)
        starts = np.flatnonzero(np.r_[True, np.diff(g.t.to_numpy().astype("datetime64[D]").astype(int)) > 0])  # whole days move together
        lo = max(5, len(starts) // 20)
        rng = np.random.default_rng([115, len(out)])
        pl = [float(y[np.roll(k, starts[int(rng.integers(lo, len(starts) - lo))])].mean()) if k.any() else np.nan for _ in range(N_PL)]
        m = float(y[k].mean()) if k.any() else np.nan
        coin = g[k].groupby("coin").y.sum()
        rest = g[k & (g.coin != coin.idxmax()).to_numpy()] if len(coin) else g[:0]
        out[e] = {"candidates": n, "picked": int(k.sum()), "picked_share": round(float(k.mean()), 3), "rank_corr": round(_rank(g), 4),
                  "picked_mean_pct": round(100 * m, 3), "all_mean_pct": round(100 * float(y.mean()), 3), "not_picked_mean_pct": round(100 * float(y[~k].mean()), 3),
                  "random_beaten_pct": round(100 * float((np.array(pl) < m).mean()), 1), "random_10_50_90": [round(100 * float(v), 3) for v in np.nanquantile(pl, [.1, .5, .9])],
                  "picked_mean_without_best_coin_pct": round(100 * float(rest.y.mean()), 3), "best_coin": str(coin.idxmax()) if len(coin) else None,
                  "picked_win_share": round(float((y[k] > 0).mean()), 3)}
    return out


def verdict_of(j: dict) -> tuple[str, dict]:
    c = {"a_picks_earn": all(j[e]["picked_mean_pct"] > 0 for e in H), "b_better_than_random": all(j[e]["random_beaten_pct"] >= 90 for e in H),
         "c_without_best_coin": all(j[e]["picked_mean_without_best_coin_pct"] > 0 for e in H), "d_ranks": all(j[e]["rank_corr"] > 0 for e in H)}
    return ("LEARNABLE" if all(c.values()) else "WEAK" if c["b_better_than_random"] and c["d_ranks"] else "NOT_LEARNABLE"), c


# ---------------------------------------------------------------------------------------------------- checks and verdict

def _fake(x: pd.DataFrame, edge: float) -> pd.DataFrame:
    """outcomes taken from random other rows (no real pairing left), plus a planted edge on two facts"""
    rng, r7 = np.random.default_rng(0), "r7"
    y = x.y.to_numpy()[rng.permutation(len(x))]
    y = y - np.median(y)
    hot = ((x[r7].rank(pct=True) > .6) & (x.fund7.rank(pct=True) > .5)).to_numpy()
    return x.assign(y=y + edge * hot)


def check() -> int:
    out: dict = {"111_instrument": json.loads((cl.OUT / "instrument.json").read_text())["pass"], "106_instrument": json.loads((ss.OUT / "instrument.json").read_text())["pass"], "sets": {}}
    C, Q = rv.days()
    F, bad = _daily(C, Q), 0
    for d in ("2023-03-07", "2024-08-15", "2026-05-02"):
        T = pd.Timestamp(d)
        G = _daily(C[C.index < T], Q[Q.index < T])
        bad += sum(not np.allclose(F[k].loc[T], G[k].loc[T], equal_nan=True) for k in F)
    out["daily_facts_using_later_data"] = bad
    ok = bad == 0
    for name in SETS:
        x = table(name)
        miss = x[_cols(x)].isna().mean()
        r = {"rows": x.groupby("era").size().to_dict(), "coins": int(x.coin.nunique()), "facts": len(_cols(x)), "worst_missing_fact_pct": [str(miss.idxmax()), round(100 * float(miss.max()), 1)],
             "missing_outcomes": int(x.y.isna().sum()), "ends_after_start": bool((x.end > x.t).all()), "in_order": bool(x.t.is_monotonic_increasing)}
        for k, edge in (("planted_1pct", .01), ("nothing_planted", 0.0)):
            j = judge(name, score(name, _fake(x, edge)))
            r[k] = {e: {a: j[e][a] for a in ("rank_corr", "random_beaten_pct", "picked_share")} for e in j}
        r["ok"] = bool(r["missing_outcomes"] == 0 and r["ends_after_start"] and r["in_order"] and all(r["planted_1pct"][e]["random_beaten_pct"] >= 90 for e in H)
                       and all(abs(r["nothing_planted"][e]["rank_corr"]) < .05 for e in H))
        ok &= r["ok"]
        out["sets"][name] = r
    out["pass"] = bool(ok and out["111_instrument"] and out["106_instrument"])
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["pass"] else 1


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    res = {"basis": "mean % per short after costs (taker 0.05 % and 3 bp per side, funding), Binance USD-M", "sets": {}}
    for name in SETS:
        z = score(name, table(name))
        j = judge(name, z)
        v, c = verdict_of(j)
        alone = {f: {e: round(_rank(z[z.era == e], f), 3) for e in SETS[name]} for f in _cols(z) if not f.startswith(("btc", "all"))}
        res["sets"][name] = {"verdict": v, "conditions": c, "eras": j, "single_facts_rank_corr": alone,
                             "by_quarter_picked_mean_pct": {str(q.date()): [int(g.pick.sum()), round(100 * float(g[g.pick].y.mean()), 2)] for q, g in z.groupby("q")}}
        print(name, json.dumps(res["sets"][name], default=str), flush=True)
    vs = [r["verdict"] for r in res["sets"].values()]
    res["verdict"] = "GO" if "LEARNABLE" in vs else "NO_GO"
    print(res["verdict"], vs)
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
