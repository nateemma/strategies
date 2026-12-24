"""100 our own regime feed: are dips still bouncing? (research/bounce_feed/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.bounce_feed.bf dips|check|run
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
DATA = STRAT.parent / "data"
OUT = HERE / "out"
SKIP = {"BTC", "ETH", "PAXG", "USDT", "USDC", "DAI", "PYUSD", "EUR", "GBP"}
CUT, TP, COST, W = 0.0945, 0.022, 0.0048, (7, 30, 90)


def _signals(d: pd.DataFrame) -> pd.Series:
    import custom_indicators as cta
    import freqtrade.vendor.qtpylib.indicators as qtpylib

    b = qtpylib.bollinger_bands(d["close"], window=20, stds=2)
    width = (b["upper"] - b["lower"]) / (b["mid"] + 1e-10)
    guard = 2.0 * (cta.RMI(d, length=14, mom=5) - 50.0) / 100.0
    return (guard < 0.3) & (width >= CUT)


def _load(sym: str) -> pd.DataFrame:
    d = pd.read_feather(DATA / "kraken_universe" / f"{sym}_USD-15m.feather")
    f = DATA / "kraken_f15" / f"{sym}_USDT-15m.feather"
    if f.exists():
        x = pd.read_feather(f)
        d = pd.concat([d, x[x.date > d.date.iloc[-1]]], ignore_index=True)
    return d


def dips() -> int:
    rows = []
    for p in sorted((DATA / "kraken_universe").glob("*_USD-15m.feather")):
        sym = p.name.split("_")[0]
        if sym in SKIP:
            continue
        d = _load(sym)
        if len(d) < 500:
            continue
        ok = (_signals(d) & (d.volume * d.close >= 1500)).to_numpy()
        o, h, c, t = d.open.to_numpy(), d.high.to_numpy(), d.close.to_numpy(), d.date
        i, last = 0, -96
        for i in np.flatnonzero(ok):
            if i < 200 or i - last < 96 or i + 96 >= len(d):
                continue
            last, e = i, o[i + 1]
            r = TP if h[i + 1: i + 97].max() >= e * (1 + TP) else c[i + 96] / e - 1
            rows.append((sym, t.iloc[i + 1], r - COST))
    x = pd.DataFrame(rows, columns=["sym", "date", "r"]).sort_values("date", ignore_index=True)
    OUT.mkdir(exist_ok=True)
    x.to_feather(OUT / "dips.feather")
    print("dips per year", x.groupby(x.date.dt.year).size().to_dict(), "pairs", x.sym.nunique())   # counts only
    return 0


def feed(x: pd.DataFrame, w: int, days) -> pd.Series:
    """per day D: mean of daily mean outcomes of dips entered in [D-1-w, D-1), so all are known at D 00:00; NaN if < 5"""
    g = x.groupby(x.date.dt.floor("1D")).r.agg(["mean", "size"])
    out = {}
    for D in days:
        s = g[(g.index >= D - pd.Timedelta(days=w + 1)) & (g.index < D - pd.Timedelta(days=1))]
        out[D] = s["mean"].mean() if s["size"].sum() >= 5 else np.nan
    return pd.Series(out)


def _s25(k: str, s: int, S, books, bear) -> dict:
    b = books[s]
    return S._est(b, {q: t.open_date.dt.date.isin(bear) for q, t in b.items()})


def _ctx():
    from research.regime_switch import screen as S
    import _crash_hold as CH

    return S, {s: S._books(s) for s in (1, 2)}, CH.bear_sets()["sma200"]


def check() -> int:
    S, books, bear = _ctx()                        # first: sets the BTC file that covers f15
    from research.old_bears.ob import trades

    t = trades()
    t["sym"] = t.pair.str.split("/").str[0]
    hit = n = 0
    for sym, g in t.groupby("sym"):
        if not (DATA / "kraken_universe" / f"{sym}_USD-15m.feather").exists():
            continue
        d = _load(sym)
        sig = pd.Series(_signals(d).to_numpy(), index=d.date)
        v = sig.reindex(pd.DatetimeIndex(g.open_date).floor("15min") - pd.Timedelta(minutes=15))
        hit, n = hit + int(v.eq(True).sum()), n + len(g)
    doc = json.loads((STRAT / "research/regime_switch/out/screen.json").read_text())["s25_calibration"]
    cal = {}
    for s in (1, 2):
        e, a = _s25("", s, S, books, bear), doc[str(s)]["actual"]
        cal[s] = {k: round(e[k] - a[k], 2) for k in ("y2022", "early", "late", "f15_total")}
    r = {"entries": n, "dip_true_share": round(hit / n, 4), "s25_estimate_minus_backtest": cal}
    r["PASS"] = bool(hit / n >= 0.9 and all(abs(v) <= 1.75 for c in cal.values() for v in c.values()))
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(r)
    return 0


def _diff(y: pd.Series, host: pd.Series, n: int = 5000) -> dict:
    d = pd.DataFrame({"y": y, "h": host.reindex(y.index).astype(bool)}).dropna()
    blk = ((d.index - d.index[0]).days // 30).to_numpy()
    g = d.assign(b=blk, p=np.where(d.h, 0, d.y), np_=~d.h, q=np.where(d.h, d.y, 0), nq=d.h).groupby("b")[["p", "np_", "q", "nq"]].sum().to_numpy(float)
    z = g[np.random.default_rng(0).integers(0, len(g), (n, len(g)))].sum(axis=1)
    z = z[(z[:, 1] > 0) & (z[:, 3] > 0)]
    b = z[:, 0] / z[:, 1] - z[:, 2] / z[:, 3]
    bp = lambda v: round(1e4 * float(v), 1)
    return {"days": len(d), "hostile_share": round(float(d.h.mean()), 3), "good_bp": bp(d.y[~d.h].mean()), "hostile_bp": bp(d.y[d.h].mean()),
            "diff_bp": bp(d.y[~d.h].mean() - d.y[d.h].mean()), "diff_10_90": [bp(v) for v in np.quantile(b, [0.1, 0.9])] if len(b) else None}


def run() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["PASS"]:
        print("REFUSED: instrument")
        return 1
    S, books, bear = _ctx()
    x = pd.read_feather(OUT / "dips.feather")
    days = pd.date_range("2018-01-01", "2026-12-06", tz="UTC")
    y = x.groupby(x.date.dt.floor("1D")).r.mean()
    host = {w: ~(feed(x, w, days) > 0) for w in W}                      # NaN -> hostile
    host["sma200"] = pd.Series([d.date() in bear for d in days], index=days)
    per = {"2018-2021": ("2018", "2021"), "2022-2026": ("2022", "2026-09-30"), "2023-2026": ("2023", "2026-09-30"),
           **{str(k): (str(k), str(k)) for k in range(2018, 2027)}}
    A = {str(k): {p: _diff(y[a:b], h) for p, (a, b) in per.items() if h[a:b].nunique() > 1} for k, h in host.items()}
    w = max(W, key=lambda k: A[str(k)]["2018-2021"]["diff_bp"])
    c = A[str(w)]
    conf = bool(c["2022-2026"]["diff_10_90"][0] > 0 and c["2023-2026"]["diff_bp"] > 0)
    doc = {"yearly_dip_bp": {int(k): round(1e4 * float(v), 1) for k, v in y.groupby(y.index.year).mean().items()},
           "A": A, "chosen_w": w, "A_confirmed": conf, "B": {}, "length_check": {}}
    print("dip outcome by year", doc["yearly_dip_bp"])
    for k in A:
        print(k, {p: A[k].get(p) for p in ("2018-2021", "2022-2026", "2023-2026")})
    print("chosen", w, "confirmed", conf)
    H = host[w]
    hset = {d.date() for d in days[H.to_numpy()]}
    allb = pd.date_range("2022-01-01", "2026-12-06", tz="UTC")
    Hv, rng = H.reindex(allb).to_numpy(bool), np.random.default_rng(0)
    shifts = rng.integers(60, len(allb) - 60, 200)
    tot = lambda e: e["y2022"] + e["early"] + e["late"]
    res = {}
    for arm in ("FEED", "BOTH"):
        rows = {}
        for s in (1, 2):
            b = books[s]
            def est(hs):
                m = {q: t.open_date.dt.date.isin(hs) & (t.open_date.dt.date.isin(bear) if arm == "BOTH" else True) for q, t in b.items()}
                return S._est(b, m)
            e, ref = est(hset), _s25("", s, S, books, bear)
            pl = [tot(est({d.date() for d in allb[np.roll(Hv, int(k))]})) for k in shifts]
            r = {"estimate": e, "S25": ref, "rule": {"risk": e["y2022"] >= -15 and e["dd2022"] <= 25, "late": e["late"] >= ref["late"] + 1,
                 "early": e["early"] >= ref["early"] - 0.25, "f15": e["f15_total"] >= ref["f15_total"] - 0.25},
                 "placebo_share_below": round(float(np.mean(np.array(pl) < tot(e))), 3)}
            r["ok"] = bool(all(r["rule"].values()) and r["placebo_share_below"] >= 0.9)
            rows[s] = r
            print(arm, s, r)
        res[arm] = {"seeds": rows, "PASS": bool(conf and all(rows[s]["ok"] for s in (1, 2)))}
    doc["B"] = res
    import os

    btc = Path(os.environ.get("FT_BEAR_BTC", DATA / "kraken_f15" / "BTC_USDT-15m.feather"))
    b0 = pd.read_feather(btc, columns=["date", "close"]).set_index("date").close.resample("1D").last().dropna()
    print("BTC file from", b0.index[0].date())
    for n in (100, 150, 200, 250, 300):
        q = (b0 < b0.rolling(n).mean()).shift(1, fill_value=False)
        bs = {d.date() for d in q.index[q]}
        doc["length_check"][n] = {s: _s25("", s, S, books, bs) for s in (1, 2)}
        print(n, "days", doc["length_check"][n])
    print("no switch", {s: S._est(books[s], {q: t.open_date.dt.date.isin([]) for q, t in books[s].items()}) for s in (1, 2)})
    print("PASS:", [a for a in res if res[a]["PASS"]] or "none")
    (OUT / "result.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT / "utils")]
    sys.exit({"dips": dips, "check": check, "run": run}[sys.argv[1]]())
