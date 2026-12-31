"""127 can the short-squeeze warning help the Kraken book's longs? (research/squeeze_longs/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.squeeze_longs.sl check|verdict
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.cost_entry import ce
from research.rv_unseen import rv
from research.short_model import sm
from research.short_side import ss
from research.squeeze import sq

OUT = Path(__file__).resolve().parent / "out"
WARN, ASK, H, N_PL, GROUP = ("ALL", "NEW"), ("ENTRY", "EXIT"), ("early", "late"), 500, 8
LAST, DAY = pd.Timestamp("2026-11-30"), pd.Timedelta("1D")


# ---------------------------------------------------------------------------------------------------- warnings

def coin_days(cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """126's facts at 00:00 UTC of every day for the book's ten coins; cut: pretend the data stop there"""
    C, Q = rv.days()
    if cut is not None:
        C, Q = C[C.index < cut], Q[Q.index < cut]
    F, T = sm._daily(C, Q), pd.date_range("2022-01-01", LAST if cut is None else cut)
    parts = []
    for s in ss.SYMS:
        x = pd.DataFrame({k: v[s].reindex(T) for k, v in F.items() if k != "market"})
        x["fund7"], x["fundz"] = _fund(s, T, cut)
        x = x.join(F["market"].reindex(T)).join(sq.facts(s, T, None if cut is None else cut - sq.LAG))
        parts.append(x.rename_axis("t").reset_index().assign(coin=s))
    return pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)


def _fund(s: str, T: pd.DatetimeIndex, cut) -> tuple:
    """111's two funding facts (crowded_longs.cl.rates) for a coin that is not in its table"""
    f = ss.funding(s)
    f.index = f.index.floor("1min")
    f = f if cut is None else f[f.index <= cut]
    d = f.groupby((f.index - pd.Timedelta("1min")).normalize() + DAY).sum()
    d = d.reindex(pd.date_range(d.index[0], d.index[-1]))
    p = d.shift(1).rolling(30, min_periods=20)
    return d.rolling(7).sum().reindex(T), ((d - p.mean()) / p.std().where(lambda v: v > 1e-9)).reindex(T)


@lru_cache(maxsize=None)
def _fits(warn: str) -> dict:
    x = sq.table("DAILY")
    c = sm._cols(x) if warn == "ALL" else sq.NEW
    X, y, out = x[c].to_numpy(float), x.y.to_numpy(), {}
    for q in pd.date_range("2022-04-01", "2026-10-01", freq="QS"):
        past = np.flatnonzero(x.end < q)
        fit = past[(x.end.iloc[past] < x.t.iloc[past].quantile(1 - sm.HELD)).to_numpy()]
        out[q] = sq._risk(X[fit], y[fit] <= np.quantile(y[fit], sq.WORST["DAILY"]), 200)
    return {"cols": c, "fits": out}


def warnings(warn: str, P: pd.DataFrame) -> pd.DataFrame:
    """score and flag per day and coin"""
    M, out = _fits(warn), []
    for q, k in M["fits"].items():
        g = P[(P.t >= q) & (P.t < q + pd.DateOffset(months=3))]
        if g.empty:
            continue
        back = P[(P.t >= q - 365 * DAY) & (P.t < q)]
        line = np.quantile(k(back[M["cols"]].to_numpy(float)), 1 - sq.RISKY)
        s = k(g[M["cols"]].to_numpy(float))
        out.append(g[["t", "coin"]].assign(score=s, flag=(s > line).astype(float)))
    return pd.concat(out, ignore_index=True)


@lru_cache(maxsize=None)
def panel(warn: str) -> dict:
    w = warnings(warn, coin_days())
    return {k: w.pivot(index="t", columns="coin", values=k) for k in ("score", "flag")}


# ---------------------------------------------------------------------------------------------------- trades

@lru_cache(maxsize=None)
def events(ask: str) -> pd.DataFrame:
    """one row per entry (or exit): coin, day, half, fold, volatility, result"""
    B = ce.book()
    key = ["pair", "open_date"] + (["close_date"] if ask == "EXIT" else [])
    d = pd.concat([B[s] for s in ce.SEEDS]).drop_duplicates(key).sort_values(["open_date", "pair"]).reset_index(drop=True)
    when = d.open_date if ask == "ENTRY" else d.close_date
    d = d.assign(coin=d.pair.str.split("/").str[0], at=pd.DatetimeIndex(when).tz_convert("UTC").tz_localize(None))
    d["day"] = d["at"].dt.normalize()
    d["half"] = np.where(d.period == "wf", d.era, d.period)
    if ask == "ENTRY":
        d["vol"], d["y"] = d.V, d.gross
    else:
        d["vol"] = d.xV
        for h in (24, 72):
            d[f"y{h}"] = np.nan
            for c, g in d.groupby("coin"):
                r = ce.raw(c)
                p = pd.Series(r.close.to_numpy(), pd.DatetimeIndex(r.date).tz_convert("UTC").tz_localize(None) + pd.Timedelta("15min"))
                f = lambda t: p.reindex(pd.DatetimeIndex(t), method="ffill", tolerance=pd.Timedelta("2h")).to_numpy()  # noqa: E731
                d.loc[g.index, f"y{h}"] = f(g["at"] + pd.Timedelta(hours=h)) / f(g["at"]) - 1
        d["y"] = d.y24
    return d[(d.day <= LAST) & d.y.notna()].reset_index(drop=True)


def _look(W: pd.DataFrame, d: pd.DataFrame, shift: int = 0, lo=None, n: int = 0) -> np.ndarray:
    """the warning of each trade's coin at the last midnight; shift: warnings moved by whole days inside a half"""
    day = d.day if not shift else lo + pd.to_timedelta(((d.day - lo).dt.days + shift) % n, unit="D")
    return W.to_numpy()[W.index.get_indexer(day), W.columns.get_indexer(d.coin)]


@lru_cache(maxsize=None)
def draws(warn: str, ask: str, half: str) -> tuple:
    """rows of the half with a warning, their flags, and the placebo flags (2 x N_PL x rows)"""
    d, W = events(ask), panel(warn)["flag"]
    d = d[(d.half == half) & d.day.isin(W.index)]
    k = _look(W, d)
    lo, n = d.day.min(), int((d.day.max() - d.day.min()).days) + 1
    rng = np.random.default_rng([127, H.index(half), WARN.index(warn), ASK.index(ask)])
    moved = np.array([_look(W, d, int(s), lo, n) for s in rng.integers(7, n - 7, N_PL)])
    order = [q for _, g in d.reset_index(drop=True).groupby("fold") for q in np.array_split(g.vol.fillna(g.vol.median()).sort_values(kind="stable").index.to_numpy(), max(len(g) // GROUP, 1))]
    match = np.tile(k, (N_PL, 1))
    for i in range(N_PL):
        for q in order:
            match[i, q] = k[rng.permutation(q)]
    return d.index.to_numpy(), k, moved, match


def _gap(y: np.ndarray, K: np.ndarray) -> np.ndarray:
    K = np.atleast_2d(K)
    a, n = K.sum(axis=1), K.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return K @ y / a - (1 - K) @ y / (n - a)


def test(y: np.ndarray, warn: str, ask: str) -> dict:
    """the rule for one warning and question; y: a result per row of events(ask)"""
    out, ok = {}, True
    for e in H:
        ix, k, moved, match = draws(warn, ask, e)
        v = y[ix]
        g = float(_gap(v, k)[0])
        beat = [100 * float((_gap(v, m) < g).mean()) for m in (moved, match)]
        out[e] = {"flagged": int(k.sum()), "not_flagged": int((1 - k).sum()), "mean_pct_flagged": round(100 * float(v[k == 1].mean()), 3), "mean_pct_not_flagged": round(100 * float(v[k == 0].mean()), 3),
                  "difference_points": round(100 * g, 3), "beats_moved_in_time_pct": round(beat[0], 1), "beats_same_volatility_pct": round(beat[1], 1)}
        ok &= g > 0 and min(beat) >= 90 and (ask == "ENTRY" or v[k == 1].mean() > 0)
    return {"helps": bool(ok), **out}


# ---------------------------------------------------------------------------------------------------- checks and verdict

def _fake(warn: str, ask: str, seed: int, gain: float) -> np.ndarray:
    """results shuffled within folds, so no real pairing is left; gain: added to flagged rows"""
    d, rng = events(ask), np.random.default_rng([seed, 127])
    y = d.y.to_numpy().copy()
    for ix in d.groupby("fold").indices.values():
        y[ix] = y[rng.permutation(ix)]
    for e in H:
        ix, k, _, _ = draws(warn, ask, e)
        y[ix] += gain * k
    return y


def check() -> int:
    r: dict = {"126_instrument": json.loads((sq.OUT / "instrument.json").read_text())["pass"]}
    P, bad, n = coin_days(), 0, 0
    c = _fits("ALL")["cols"]
    r["missing_facts_pct_2023_on"] = {k: v for k, v in (100 * P[P.t >= "2023-01-01"][c].isna().mean()).round(1).items() if v > 1}
    for t in pd.DatetimeIndex(np.random.default_rng(1).choice(pd.date_range("2022-05-01", LAST), 10, replace=False)):
        a, b = (x[x.t == t].set_index("coin")[c].astype(float) for x in (P, coin_days(t)))
        n += int(a.notna().sum().sum())
        bad += int((~np.isclose(a, b, equal_nan=True)).sum())
    r["facts_compared"], r["facts_using_later_data"] = n, bad
    ok = r["126_instrument"] and bad == 0 and n > 1000
    r["tests"] = {}
    for w in WARN:
        W = panel(w)
        r[f"flagged_share_of_coin_days_{w}"] = {str(y): round(float(g.stack().mean()), 3) for y, g in W["flag"].groupby(W["flag"].index.year)}
        ok &= bool(np.isfinite(W["score"].to_numpy()).all())
        for a in ASK:
            d = events(a)
            z = {e: {"rows": int((d.half == e).sum()), "with_warning": len(draws(w, a, e)[1]), "flagged": int(draws(w, a, e)[1].sum())} for e in H}
            cover = all(v["with_warning"] >= .95 * v["rows"] for v in z.values()) and all(40 <= v["flagged"] <= v["with_warning"] - 40 for v in z.values())
            won = {g: sum(test(_fake(w, a, k, g), w, a)["helps"] for k in range(100)) for g in (0, .01, .02)}
            z |= {"passes_with_nothing_planted": won[0], "finds_1_point": won[.01], "finds_2_points": won[.02], "resolved": won[.02] >= 50}
            ok &= cover and won[0] <= 10
            r["tests"][f"{w} {a}"] = z
            print(w, a, z, flush=True)
    r["pass"] = bool(ok and any(v["resolved"] for v in r["tests"].values()))
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0 if r["pass"] else 1


def verdict() -> int:
    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    res: dict = {"basis": "% of stake per trade before costs (ENTRY); Kraken price change in the 24 hours after the exit (EXIT)", "tests": {}}
    for w in WARN:
        W = panel(w)
        for a in ASK:
            d = events(a)
            t = test(d.y.to_numpy(), w, a)
            t["verdict"] = "HELPS" if t["helps"] else "NO_HELP" if ins["tests"][f"{w} {a}"]["resolved"] else "UNRESOLVED"
            k = d[d.day.isin(W["flag"].index)]
            k = k.assign(flag=_look(W["flag"], k), score=_look(W["score"], k))
            cols = ["y"] if a == "ENTRY" else ["y24", "y72"]
            t["other"] = {e: {"rows": len(g), "flagged_share": round(float(g.flag.mean()), 3), "score_result_rank_corr": round(float(g.score.corr(g.y, method="spearman")), 3), "score_volatility_rank_corr": round(float(g.score.corr(g.vol, method="spearman")), 3),
                              **{c: {"flagged": round(100 * float(g[c][g.flag == 1].mean()), 2), "not_flagged": round(100 * float(g[c][g.flag == 0].mean()), 2)} for c in cols}} for e, g in k.groupby("half")}
            res["tests"][f"{w} {a}"] = t
        d = events("ENTRY")
        held = [(c, x, h) for c, x, z, h in zip(d.coin, d.day, pd.DatetimeIndex(d.close_date).tz_convert("UTC").tz_localize(None).normalize(), d.half) for x in pd.date_range(x + DAY, z) if x in W["flag"].index]
        g = pd.DataFrame(held, columns=["coin", "day", "half"])
        res[f"flagged_share_of_midnights_in_open_trades_{w}"] = g.assign(f=_look(W["flag"], g)).groupby("half").f.mean().round(3).to_dict()
    res["verdict"] = "HELPS" if any(t["helps"] for t in res["tests"].values()) else "NO_HELP"
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
