"""118 117's short rule, unchanged, on Binance futures coins it has not seen (research/short_unseen/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_unseen.su fetch|check|verdict
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from research.rv_unseen import rv
from research.short_side import ss

HERE = Path(__file__).resolve().parent
OUT, MAN = HERE / "out", HERE / "manifest.json"
BAR, DAY = pd.Timedelta("15min"), pd.Timedelta("1D")
TGT, STP, HOLD, LOW, SIDE, SLIP = .08, .04, 480, .1, .0008, .001                 # 117's rule and costs
CLOCKS, N_PL, H = (0, 1, 2, 3), 200, ("early", "late")
ERA = {"y22": ("2022-01-01", "2023-01-01", 1.0), "early": ("2023-01-01", "2024-12-21", ss.YEARS["early"]),
       "late": ("2024-12-21", "2026-09-07", ss.YEARS["late"]), "f15": ("2026-09-07", "2026-11-25", 1.0)}
UNI = json.loads(rv.UNI.read_text())


# ---------------------------------------------------------------------------------------------------- data

def fetch() -> int:
    """each listed month, the next one (open trades) and the four before it (the guard's 97 days)"""
    need = {(s, str(pd.Period(m) + k)) for m, v in UNI.items() for s in v for k in range(-4, 2)}
    rv.download({(s, m) for s, m in need if m <= rv.MONTHS[-1]}, set(), MAN)
    return 0


@lru_cache(maxsize=None)
def _names() -> dict:
    by: dict = {}
    for n in json.loads(MAN.read_text())["files"]:
        by.setdefault(n.split("USDT-")[0], []).append(n)
    return by


@lru_cache(maxsize=None)
def raw(s: str) -> tuple[pd.DataFrame, pd.Series]:
    if s in ss.SYMS:
        d = ss.candles(s)[0]
        return d.set_index(pd.to_datetime(d.date, utc=True).dt.tz_localize(None))[["open", "high", "low", "close"]], ss.funding(s)
    N = sorted(_names()[s])
    k = [ss._zip_csv(rv.K1D.parent / "um_klines_15m_days" / s / n if n[-14:-4] in rv.HOLES else ss.KL / f"{s}USDT" / n, usecols=range(6), names=ss.D.COLS) for n in N if "-15m-" in n]
    d = pd.concat(k)
    d.index = pd.to_datetime(d.open_time.astype("int64"), unit="ms")
    f = [ss._zip_csv(ss.FU / f"{s}USDT" / n, header=0, skiprows=0) for n in N if "fundingRate" in n]
    f = pd.concat(f) if f else pd.DataFrame({"calc_time": [], "last_funding_rate": []})
    return (d[~d.index.duplicated()].sort_index()[["open", "high", "low", "close"]].astype(float),
            pd.Series(f.last_funding_rate.to_numpy(float), pd.to_datetime(f.calc_time.astype("int64"), unit="ms")).sort_index())


def pieces(d: pd.DataFrame) -> list:
    """unbroken stretches: cut where candles are missing for more than a day, smaller holes filled as in 106"""
    out = []
    for _, g in d.groupby((d.index.to_series().diff() > DAY).cumsum()):
        g = g.reindex(pd.date_range(g.index[0], g.index[-1], freq=BAR))
        c = g.close.ffill()
        out.append(g.assign(close=c).apply(lambda v: v.fillna(c)))
    return out


# ---------------------------------------------------------------------------------------------------- trades

def signal(g: pd.DataFrame, clock: int, low: float = LOW) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """entry bars on this clock, whether 117's guard holds at the bar before each, and whether it could be judged"""
    lc = np.log(g.close)
    height, fall = lc - lc.rolling(672).min(), lc.diff(96)
    e = np.flatnonzero((g.index.hour * 60 + g.index.minute) % 240 == 60 * clock)
    e = e[e > 0]
    rank = height.iloc[e - 1].rolling(540, min_periods=360).rank(pct=True).to_numpy()
    return e, (rank <= low) & (fall.iloc[e - 1].to_numpy() < 0), np.isfinite(rank)


@njit(cache=True)
def _exits(o, h, l, c, E, slip):  # noqa: E741
    """exit bar, price, reason (0 target, 1 stop, 2 time, 3 trading stopped)"""
    out = np.empty((len(E), 3))
    for i in range(len(E)):
        e = E[i]
        up, dn = o[e] * (1 + STP), o[e] * (1 - TGT)
        n = min(e + HOLD, len(o))
        if n < len(o):
            q, x, w = e + HOLD, o[e + HOLD], 2
        else:
            q, x, w = len(o) - 1, c[-1], 3
        for k in range(e, n):
            if h[k] >= up:
                q, x, w = k, max(up, o[k]) * (1 + slip), 1
                break
            if l[k] <= dn:
                q, x, w = k, dn, 0
                break
        out[i, 0], out[i, 1], out[i, 2] = q, x, w
    return out


@lru_cache(maxsize=None)
def coin(s: str, clock: int, side: float = SIDE, slip: float = SLIP) -> pd.DataFrame:
    """every possible entry of a coin: signal, outcome, steps until the coin is free again"""
    d, F = (x.set_axis(x.index.as_unit("ns")) for x in raw(s))
    rows = []
    for g in pieces(d):
        o, h, l, c = (g[k].to_numpy() for k in ("open", "high", "low", "close"))  # noqa: E741
        e, sig, ok = signal(g, clock)
        if not len(e):
            continue
        r = _exits(o, h, l, c, e, slip)
        k, x = r[:, 0].astype(int), r[:, 1]
        t = g.index
        f = F[(F.index >= t[0]) & (F.index < t[-1] + BAR)]
        ft = f.index.floor("1min")
        cum = np.r_[0.0, np.cumsum(f.to_numpy() * o[np.clip(t.searchsorted(f.index, "right") - 1, 0, None)])]
        fund = (cum[ft.searchsorted(t[k], "right")] - cum[ft.searchsorted(t[e], "right")]) / o[e]
        rows.append(pd.DataFrame({"sig": sig, "ok": ok, "y": 1 - x / o[e] - side * (1 + x / o[e]) + fund, "fund": fund, "why": r[:, 2].astype(int),
                                  "close": t[k], "busy": (k - e + 1 + 15) // 16}, t[e]))
    return pd.concat(rows)


@njit(cache=True)
def _take(pick, busy):
    """one open short per coin"""
    out = np.zeros(pick.shape, np.bool_)
    for j in range(pick.shape[1]):
        free = 0
        for i in range(pick.shape[0]):
            if i >= free and pick[i, j]:
                out[i, j] = True
                free = i + busy[i, j]
    return out


@lru_cache(maxsize=None)
def grid(clock: int, old: bool = False, side: float = SIDE, slip: float = SLIP) -> dict:
    """time x coin arrays, and which coin holds each of the 30 list places"""
    t = pd.date_range("2022-01-01", "2026-11-25", freq="4h", inclusive="left") + pd.Timedelta(hours=clock)
    names = list(ss.SYMS) if old else sorted({s for v in UNI.values() for s in v})
    K = {s: coin(s, clock, side, slip).reindex(t) for s in names}
    A = {c: np.column_stack([K[s][c].to_numpy() for s in names]) for c in ("sig", "ok", "y", "fund", "why", "busy", "close")}
    at = {s: j for j, s in enumerate(names)}
    slot = np.tile(np.arange(10), (len(t), 1)) if old else np.array([[at[s] for s in UNI[m]] for m in t.strftime("%Y-%m")])
    era = np.full(len(t), "", object)
    for e, (a, z, _) in ERA.items():
        era[(t >= a) & (t < z)] = e
    live = np.isfinite(A["y"].astype(float))
    return {"t": t, "names": names, "slot": slot, "era": era, "live": live, "sig": A["sig"] == 1, "ok": A["ok"] == 1, "y": np.nan_to_num(A["y"].astype(float)),
            "fund": A["fund"], "why": A["why"], "close": A["close"], "busy": np.nan_to_num(A["busy"].astype(float)).astype(np.int64)}


def trades(G: dict, move: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """taken shorts and their list places; move: whole days each period's signals are shifted by"""
    n, row = len(G["t"]), np.arange(len(G["t"]))[:, None]
    q = G["sig"][row, G["slot"]]
    for e, d in (move or {}).items():
        w = np.flatnonzero(G["era"] == e)
        q[w] = q[np.roll(w, 6 * d)]
    pick, place = np.zeros(G["sig"].shape, bool), np.zeros(G["sig"].shape, int)
    pick[row, G["slot"]], place[row, G["slot"]] = q, np.arange(G["slot"].shape[1])
    assert len(pick) == n
    return _take(pick & G["live"], G["busy"]), place


def table(G: dict) -> pd.DataFrame:
    x, place = trades(G)
    i, j = np.nonzero(x)
    return pd.DataFrame({"coin": np.array(G["names"])[j], "open": G["t"][i], "close": pd.to_datetime(G["close"][i, j]), "why": G["why"][i, j].astype(int), "y": G["y"][i, j],
                         "fund": G["fund"][i, j].astype(float), "era": G["era"][i], "panel": place[i, j] // 10, "place": place[i, j]})


def yr(d: pd.DataFrame, books: int) -> dict:
    """%/yr of the wallet: 900 on 10,000 a short, mean over `books` books (panels x clocks)"""
    return {e: round(9 * float(d.y[d.era == e].sum()) / n / books, 2) for e, (_, _, n) in ERA.items()}


# ---------------------------------------------------------------------------------------------------- checks

def check() -> int:
    a = json.loads((HERE.parent / "short_rules" / "out" / "audit.json").read_text())
    want = {0: a["rebuilt"], **{int(k): v for k, v in a["clock_moved_hours"].items()}}
    out: dict = {"old_coins": {c: {"here": yr(table(grid(c, True)), 1), "117": want[c]} for c in CLOCKS}}
    gap = max(abs(v["here"][e] - v["117"][e]) for v in out["old_coins"].values() for e in ("y22", *H))
    out["largest_difference"] = round(gap, 3)
    m = json.loads(MAN.read_text())
    out["files"], out["absent"] = len(m["files"]), m["absent"]
    out["coins"] = len({s for v in UNI.values() for s in v})
    out["old_coins_in_lists"] = sum(s in ss.SYMS for v in UNI.values() for s in v)
    bad, n, gone = {}, 0, set()
    for c in CLOCKS:
        G = grid(c)
        row = np.arange(len(G["t"]))[:, None]
        ok = (G["live"] & G["ok"])[row, G["slot"]]
        for i, p in zip(*np.nonzero(~ok)):
            s = G["names"][G["slot"][i, p]]
            if G["t"][i] > raw(s)[0].index[-1]:
                gone.add(s)
            else:
                bad[s] = bad.get(s, 0) + 1
        n += ok.size
    out["listed_times_not_usable_pct"], out["by_coin"], out["stopped_while_listed"] = round(100 * sum(bad.values()) / n, 2), bad, sorted(gone)
    listed = {(s, k) for k, v in UNI.items() for s in v}
    nf = sorted((s, k) for s, k in listed if f"{s}USDT-fundingRate-{k}.zip" not in m["files"] and f"{s}USDT-15m-{k}.zip" in m["files"])
    out["listed_months_without_funding"], out["same_pct"] = nf, round(100 * len(nf) / len(listed), 2)
    later = tested = 0
    for d in ("2022-05-10", "2024-03-15", "2026-01-20"):                          # the same row from data cut there
        for s in UNI[d[:7]]:
            for c in CLOCKS:
                cut = pd.Timestamp(d) + pd.Timedelta(hours=c)
                g = [p for p in pieces(raw(s)[0][lambda x: x.index <= cut]) if p.index[-1] == cut]
                if g:
                    e, sig, _ = signal(g[0], c)
                    tested += 1
                    later += bool(sig[-1]) != bool(coin(s, c).sig.loc[cut])
    out["signals_tested_from_cut_data"], out["signals_using_later_data"] = tested, later
    out["cuts_inside_history"] = {s: [str(p.index[0])[:16] for p in q[1:]] for s in grid(0)["names"] if len(q := pieces(raw(s)[0])) > 1}
    out["pass"] = bool(gap <= .02 and out["old_coins_in_lists"] == 0 and out["listed_times_not_usable_pct"] <= 1 and out["same_pct"] <= 2 and later == 0 and tested > 300)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["pass"] else 1


# ---------------------------------------------------------------------------------------------------- verdict

def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    from research.cash_hurdle.cash import add_floor

    def everything(**k) -> pd.DataFrame:
        return pd.concat([table(grid(c, **k)).assign(clock=c) for c in CLOCKS], ignore_index=True)

    d = everything()
    n = yr(d, 12)
    r: dict = {"basis": "%/yr of a 10,000 wallet, 900 a short (totals for 2022 and f15); mean of three 10-coin panels and four clocks; Binance USD-M, taker 0.05 % + 3 bp per side, stops 10 bp worse, funding",
               "net": n, "by_clock": {c: yr(d[d.clock == c], 3) for c in CLOCKS}, "by_panel": {p: yr(d[d.panel == p], 4) for p in range(3)}}
    tot = d[d.era.isin(H)].groupby(["era", "coin"]).y.sum().unstack(0).fillna(0)
    best = str(sum(tot[e] / ERA[e][2] for e in H).idxmax())
    r["best_coin"], r["without_best_coin"] = best, yr(d[d.coin != best], 12)
    G, pl = [grid(c) for c in CLOCKS], []
    for i in range(N_PL):
        g = np.random.default_rng([118, i])
        mv = {}
        for e in ERA:
            days = int((G[0]["era"] == e).sum()) // 6
            mv[e] = int(g.integers(max(5, days // 20), days - max(5, days // 20)))
        x = [np.where(trades(q, mv)[0], q["y"], 0).sum(axis=1) for q in G]
        pl.append({e: 9 * sum(float(v[q["era"] == e].sum()) for v, q in zip(x, G)) / ERA[e][2] / 12 for e in ERA})
    P = pd.DataFrame(pl)
    r["placebos_beaten_pct"] = {e: round(100 * float((P[e] < n[e]).mean()), 1) for e in P}
    r["placebo_10_50_90"] = {e: P[e].quantile([.1, .5, .9]).round(2).tolist() for e in P}
    c = {"a_earns": min(n[e] for e in ("y22", *H)) > 0, "b_placebos": min(r["placebos_beaten_pct"][e] for e in H) >= 90, "c_without_best_coin": min(r["without_best_coin"][e] for e in H) > 0,
         "d_panels": all(sum(v[e] > 0 for v in r["by_panel"].values()) >= 2 for e in H), "e_clocks": all(sum(v[e] > 0 for v in r["by_clock"].values()) >= 3 for e in H)}
    r["conditions"] = c
    r["verdict"] = "CONFIRMED" if all(c.values()) else "LEANS" if min(n[e] for e in H) > 0 else "NOT_CONFIRMED"
    r["cash_floor"] = add_floor({e: n[e] for e in H}, basis=r["basis"])
    d["pct"] = 9 * d.y / 12
    why = d.why.map({0: "target", 1: "stop", 2: "time", 3: "trading stopped"})
    r["trades_per_book"] = (d.groupby("era").size() / 12).round(0).to_dict()
    r["win_share"], r["mean_trade_pct"] = d.groupby("era").y.apply(lambda v: round(float((v > 0).mean()), 3)).to_dict(), (100 * d.groupby("era").y.mean()).round(3).to_dict()
    r["exits_share"] = d.groupby("era").apply(lambda v: why[v.index].value_counts(normalize=True).round(3).to_dict()).to_dict()
    r["funding"] = {e: round(9 / 12 * float(d.fund[d.era == e].sum()) / ERA[e][2], 2) for e in ERA}
    r["worst_trade_pct"] = round(100 * float(d.y.min()), 1)
    r["by_year"] = d.groupby(d.open.dt.year).pct.sum().round(1).to_dict()
    r["by_quarter"] = d.groupby(d.open.dt.to_period("Q").astype(str)).pct.sum().round(1).to_dict()
    r["coins_positive"] = {e: f"{int((tot[e] > 0).sum())} of {int((tot[e] != 0).sum())}" for e in H}
    r["coins"] = {e: {"best": (.75 * tot[e]).nlargest(5).round(1).to_dict(), "worst": (.75 * tot[e]).nsmallest(5).round(1).to_dict()} for e in H}
    r["risk"] = {}
    for e in ERA:
        q = d[d.era == e].sort_values("close")
        eq, day = np.r_[0, q.pct.cumsum()], q.groupby(q.close.dt.normalize()).pct.sum()
        r["risk"][e] = {"drawdown_pts": round(float((np.maximum.accumulate(eq) - eq).max()), 1), "total": round(float(q.pct.sum()), 1), "without_5_best_days": round(float(q.pct.sum() - day.nlargest(5).sum()), 1)}
    r["cost_15bp"], r["cost_25bp"], r["stops_1pct_worse"] = (yr(everything(**k), 12) for k in ({"side": .0015}, {"side": .0025}, {"slip": .01}))
    W, L = d.set_index("close").pct.resample("1W").sum(), ss._long(1).set_index("close_date").net.resample("1W").sum()
    btc = pd.read_feather(ss.D.OUT_DIR / "BTC_USDT-15m.feather")
    btc = pd.Series(btc.close.to_numpy(float), pd.to_datetime(btc.date, utc=True).dt.tz_localize(None)).resample("1W").last().pct_change()
    r["weekly_corr"] = {"BTC": round(float(W.corr(btc)), 3), "long_book": round(float(W.corr(L)), 3)}
    (OUT / "verdict.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit({"fetch": fetch, "check": check, "verdict": verdict}[sys.argv[1]]())
