"""108 relative value and slow trend shorts on Binance futures (research/short_ideas/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_ideas.si check|verdict

One daily decision per coin from closed daily candles, traded at the open of the 00:15 UTC bar.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.short_side import ss

OUT = Path(__file__).resolve().parent / "out"
SYMS, W, N_PL = list(ss.SYMS), ss.WALLET, 200
LOOK, SLEEVES, TOP, SMA = {"RV30": 30, "RV90": 90}, 7, 3, 50
ARMS = ("RV30", "RV90", "TS")
DAY = pd.Timedelta("1D")


@lru_cache(maxsize=None)
def eras() -> dict:
    out: dict = {}
    for f in ss.folds():
        a, z = out.get(f["era"], (f["a"], f["z"]))
        assert f["era"] not in out or f["a"] == z, f"gap before {f['id']}"
        out[f["era"]] = (a, f["z"])
    return out


@lru_cache(maxsize=None)
def data() -> dict:
    """daily closes (index: the day they close into), 00:15 opens, and per day the funding paid per unit held over it"""
    px = pd.DataFrame({s: ss.candles(s)[0].set_index("date").open for s in SYMS})
    cl = pd.DataFrame({s: ss.candles(s)[0].set_index("date").close for s in SYMS})
    px.index, cl.index = px.index.tz_localize(None), cl.index.tz_localize(None)
    close = cl[cl.index.time == pd.Timestamp("23:45").time()]
    close.index = close.index.normalize() + DAY
    ex = px[px.index.time == pd.Timestamp("00:15").time()]
    ex.index = ex.index.normalize()
    fund = {}
    for s in SYMS:
        f = ss.funding(s)
        t = f.index.floor("1min")
        p = px[s].reindex(t, method="ffill").to_numpy()
        day = (t - pd.Timedelta("15min")).normalize()          # held from 00:15 to the next 00:15
        fund[s] = pd.Series(f.to_numpy() * p, day).groupby(level=0).sum()
    fund = pd.DataFrame(fund).reindex(ex.index).fillna(0.0)
    return {"close": close, "ex": ex, "fund": fund, "bear": pd.Series([d.date() in ss._bear() for d in ex.index], ex.index)}


def signal(arm: str, close: pd.DataFrame, bear: pd.Series, syms: list) -> pd.DataFrame:
    """target share of the wallet per coin, decided at each day's 00:00 from closed days only"""
    c = close[syms]
    if arm in LOOK:
        r = (c / c.shift(LOOK[arm])).rank(axis=1, method="first")
        w = (r > len(syms) - TOP).astype(float) - (r <= TOP).astype(float)
        return w.where(r.notna().all(axis=1), 0.0) * 0.5 / TOP
    low = c < c.rolling(SMA).mean() if arm == "TS" else c.notna()   # TSALL: every coin
    return -low.astype(float).mul(bear.reindex(c.index).fillna(False).astype(float), axis=0) / len(SYMS)


def units(arm: str, w: np.ndarray, px: np.ndarray) -> np.ndarray:
    """coins held over each day. RV: 7 sleeves, one reset a day, each held 7 days. TS: opened and closed when the signal changes"""
    if arm in LOOK:
        u = np.empty((SLEEVES, *w.shape))
        for k in range(SLEEVES):
            at = np.arange(len(w)) // SLEEVES * SLEEVES + k     # this sleeve's resets; day 0 fills all of them
            at = np.where(at > np.arange(len(w)), at - SLEEVES, at).clip(0)
            u[k] = (w[at] / px[at]) * W / SLEEVES
        return u.sum(axis=0)
    u = np.zeros_like(w)
    for i in range(len(w)):
        for j in range(w.shape[1]):
            u[i, j] = 0.0 if w[i, j] == 0 else u[i - 1, j] if i and u[i - 1, j] else w[i, j] * W / px[i, j]
    return u


def simulate(u: np.ndarray, px: np.ndarray, fund: np.ndarray) -> dict:
    """u: units held over day i (rows), px: one more row than u; opened and closed at the ends of the window"""
    trade = np.abs(np.diff(np.vstack([np.zeros(u.shape[1]), u, np.zeros(u.shape[1])]), axis=0)) * px
    trade[-2] += trade[-1]
    trade = trade[:-1]
    return {"gross": u * np.diff(px, axis=0), "funding": -u * fund, "cost": trade * (ss.TAKER + ss.SPREAD),
            "cost3": trade * (ss.TAKER + 3 * ss.SPREAD), "turnover": trade}


def run(arm: str, era: str, syms: list | None = None, seed: int | None = None) -> pd.DataFrame:
    D, syms = data(), syms or SYMS
    a, z = eras()[era]
    z = min(z, D["ex"].index[-1])                               # the last period ends with the data
    days = pd.date_range(a, z, freq="1D")
    w = signal(arm, D["close"], D["bear"], syms).reindex(days[:-1])
    px, fund = D["ex"][syms].reindex(days), D["fund"][syms].reindex(days[:-1])
    if w.isna().any().any() or px.isna().any().any():
        raise SystemExit(f"REFUSED: missing days in {era}")
    v = w.to_numpy()
    if seed is not None:
        rng = np.random.default_rng([108, seed])
        if arm in LOOK:
            v = v[:, rng.permutation(len(syms))]                 # coins swap signals for the whole period
        else:
            v = np.roll(v, int(rng.integers(30, len(v) - 30)), axis=0)
    u = units(arm, v, px.to_numpy())
    r = simulate(u, px.to_numpy(), fund.to_numpy())
    net = r["gross"] + r["funding"] - r["cost"]
    d = pd.DataFrame({k: x.sum(axis=1) for k, x in r.items()}, index=days[:-1])
    d["net"], d["net3"] = net.sum(axis=1), d.gross + d.funding - d.cost3
    d["held"], d["skew"] = (np.abs(u) * px.to_numpy()[:-1]).sum(axis=1), (u * px.to_numpy()[:-1]).sum(axis=1)
    d["era"], d["close_date"], d["open_date"] = era, days[1:], days[:-1]
    d.attrs["coin"] = dict(zip(syms, net.sum(axis=0)))
    return d


def check() -> int:
    D, out = data(), {}
    out["eras"] = {k: [str(x) for x in v] for k, v in eras().items()}
    out["missing_bars_pct"] = {s: round(100 * ss.candles(s)[1] / len(ss.candles(s)[0]), 3) for s in SYMS}
    rng = np.random.default_rng(1)
    px = 100 * np.exp(np.cumsum(rng.normal(0, .04, (61, 4)), axis=0))
    fund = rng.normal(0, .02, (60, 4))
    w = rng.integers(-1, 2, (60, 4)) / 4
    err = []
    for arm in ("RV30", "TS"):
        u = units(arm, w, px)
        cash, held = 0.0, np.zeros(4)                           # plain cash ledger, coin by coin
        sleeves = [np.zeros(4) for _ in range(SLEEVES)]
        for i in range(61):
            if i == 60:
                tgt = np.zeros(4)
            elif arm == "TS":
                tgt = np.array([0 if w[i, j] == 0 else held[j] if held[j] else w[i, j] * W / px[i, j] for j in range(4)])
            else:
                for k in range(SLEEVES):
                    if i == 0 or i % SLEEVES == k:
                        sleeves[k] = w[i] * W / SLEEVES / px[i]
                tgt = np.sum(sleeves, axis=0)
            for j in range(4):
                q = tgt[j] - held[j]
                cash -= q * px[i, j] + abs(q) * px[i, j] * 0.0006
                if i < 60:
                    cash -= tgt[j] * fund[i, j]
            held = tgt
        r = simulate(u, px, fund)
        err.append(abs(cash - (r["gross"] + r["funding"] - r["cost"]).sum()))
    out["ledger_error_usd"] = float(max(err))
    f = pd.Series(1.0, [pd.Timestamp("2024-01-01")])            # a short must receive a positive rate
    out["short_receives_positive_funding"] = bool(simulate(np.array([[-1.0]]), np.array([[1.0], [1.0]]), f.to_numpy()[None])["funding"][0, 0] > 0)
    look = 0
    for arm in ARMS:
        full = signal(arm, D["close"], D["bear"], SYMS)
        for cut in ("2022-05-10", "2024-03-03", "2026-02-02"):
            t = pd.Timestamp(cut)
            look += int((signal(arm, D["close"][:t], D["bear"][:t], SYMS).loc[t] != full.loc[t]).sum())
    out["signals_changed_by_future_data"] = look
    B = json.loads((ss.HERE / "manifest.json").read_text())
    out["candle_files"] = len(B)
    out["neutral_at_reset"] = bool(all(np.allclose(signal(a, D["close"], D["bear"], SYMS).sum(axis=1), 0) for a in LOOK))
    b = {e: float(D["bear"][a:z - DAY].mean()) for e, (a, z) in eras().items()}
    out["bear_day_share"] = {k: round(v, 3) for k, v in b.items()}
    out["days_with_a_trend_short"] = {e: round(float((signal("TS", D["close"], D["bear"], SYMS)[a:z - DAY] != 0).any(axis=1).mean()), 3) for e, (a, z) in eras().items()}
    c = D["close"]
    out["daily_close_vs_next_0015_open_max_median_pct"] = round(float(100 * (D["ex"] / c.reindex(D["ex"].index) - 1).abs().median().max()), 3)
    out["pass"] = bool(max(out["missing_bars_pct"].values()) <= 0.5 and max(err) < 1e-6 and out["short_receives_positive_funding"] and look == 0
                       and out["neutral_at_reset"] and out["daily_close_vs_next_0015_open_max_median_pct"] < 1.0)
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


def _all(arm: str, **k) -> tuple[pd.DataFrame, dict]:
    parts = {e: run(arm, e, **k) for e in eras()}
    return pd.concat(parts.values(), ignore_index=True), {e: p.attrs["coin"] for e, p in parts.items()}


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    res: dict = {"basis": "%/yr of a 10,000 wallet in the halves, totals for 2022 and f15; Binance USD-M, taker 0.05 %, 1 bp spread, funding", "arms": {}}
    H, wf = ("early", "late"), ["early", "late"]
    Dm = data()["ex"].pct_change().shift(-1).mean(axis=1)
    for arm in (*ARMS, "TSALL"):
        d, coin = _all(arm)
        n = ss._pct(d)
        r = {"net": n, **{k: ss._pct(d, k) for k in ("gross", "cost", "funding", "net3")},
             "mean_held_usd": d.groupby("era").held.mean().round(0).to_dict(), "peak_held_usd": round(float(d.held.max())),
             "yearly_turnover_x_wallet": {e: round(float(g.turnover.sum() / W / (len(g) / 365.25)), 1) for e, g in d.groupby("era")},
             "drawdown": {"y22": ss._dd(d[d.era == "y22"]), "2023_26": ss._dd(d[d.era.isin(wf)])},
             "beta_to_equal_weight": {e: round(float(np.polyfit(Dm.reindex(g.open_date).to_numpy() * W, g.net.to_numpy(), 1)[0]), 3) for e, g in d.groupby("era")},
             "by_coin_pct": {e: {k: round(100 * v / W, 2) for k, v in sorted(c.items(), key=lambda x: -x[1])} for e, c in coin.items()},
             "by_quarter_pct": (100 * d.groupby(d.open_date.dt.to_period("Q").astype(str)).net.sum() / W).round(1).to_dict()}
        tot = pd.Series(coin["early"]) / ss.YEARS["early"] + pd.Series(coin["late"]) / ss.YEARS["late"]
        r["best_coin"] = tot.idxmax()
        r["net_without_best_coin"] = ss._pct(_all(arm, syms=[s for s in SYMS if s != r["best_coin"]])[0])
        pl = pd.DataFrame([ss._pct(_all(arm, seed=k)[0]) for k in range(N_PL)])
        r["placebos_beaten_pct"] = {e: round(100 * float((pl[e] < n[e]).mean()), 1) for e in pl}
        r["placebo_10_50_90"] = {e: [round(float(q), 2) for q in pl[e].quantile([.1, .5, .9])] for e in pl}
        r["together"] = {}
        for s in (1, 2):
            L = ss._long(s)
            T = pd.concat([L, d[d.era != "f15"][["era", "net", "close_date"]]], ignore_index=True)
            r["together"][s] = {"long": ss._pct(L), "both": ss._pct(T), "dd22": [ss._dd(L[L.era == "y22"]), ss._dd(T[T.era == "y22"])],
                                "dd2326": [ss._dd(L[L.era.isin(wf)]), ss._dd(T[T.era.isin(wf)])]}
        c = {"a_halves": all(n[e] > 0 for e in H), "a_2022": n["y22"] > 0, "b_placebos": min(r["placebos_beaten_pct"][e] for e in H) >= 90,
             "c_together": all(x["both"]["y22"] > x["long"]["y22"] and x["dd22"][1] <= x["dd22"][0] and x["dd2326"][1] <= x["dd2326"][0] + 2
                               for x in r["together"].values()),
             "d_without_best_coin": all(r["net_without_best_coin"][e] > 0 for e in H)}
        r["conditions"], r["cash_floor"] = c, add_floor({e: n[e] for e in H}, basis=res["basis"])
        r["verdict"] = "not judged (comparison)" if arm == "TSALL" else "EDGE" if all(c.values()) else "LEANS" if c["a_halves"] else "NO_EDGE"
        res["arms"][arm] = r
        print(arm, json.dumps(r, default=str), flush=True)
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print({a: r["verdict"] for a, r in res["arms"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
