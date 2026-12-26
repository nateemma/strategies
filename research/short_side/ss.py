"""106 short side, step 1 (research/short_side/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_side.ss fetch|check|workers|verdict
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from research.exit_coupling import paths as P
from research.rules_sandbox import replay as R
from research.venue_global import data as D
from research.venue_global import readout as RO  # sets this venue's crash flags and bear days
from research.venue_kraken.tiers import YEARS
from utils.ExitPolicy import ExitParams

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
KL, FU = D.EXT / "um_klines_15m", D.EXT / "um_funding"
SYMS = D.TRADED
MONTHS = [str(m) for m in pd.period_range("2021-01", "2026-11", freq="M")]
END = pd.Timestamp("2026-12-01")
TAKER, SPREAD, WALLET = 0.0005, 0.0001, 10000.0
BAR = pd.Timedelta(minutes=15)
GUARD, WIDTH = 0.3, 0.035
ARMS = ("M", "M25")
N_PL = 100


# ---------------------------------------------------------------------------------------------------- data

def fetch() -> int:
    def one(a):
        s, m = a
        name = f"{s}USDT-15m-{m}.zip"
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{s}USDT/15m/{name}"
        f = KL / f"{s}USDT" / name
        want = D._get(url + ".CHECKSUM")
        if want is None:
            return name, None
        want = want.decode().split()[0]
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != want:
            body = D._get(url)
            if body is None or hashlib.sha256(body).hexdigest() != want:
                raise SystemExit(f"REFUSED: checksum mismatch {name}")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(body)
        return name, want

    with ThreadPoolExecutor(8) as ex:
        man = dict(ex.map(one, [(s, m) for s in SYMS for m in MONTHS]))
    (HERE / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print("files", len(man), "not in the archive", [k for k, v in man.items() if v is None])
    return 0


def _zip_csv(f: Path, **k) -> pd.DataFrame:
    with zipfile.ZipFile(f) as z:
        txt = z.read(z.namelist()[0]).decode()
    return pd.read_csv(io.StringIO(txt), **({"header": None, "skiprows": 0 if txt[:1].isdigit() else 1} | k))


@lru_cache(maxsize=None)
def candles(s: str) -> tuple[pd.DataFrame, int]:
    man = json.loads((HERE / "manifest.json").read_text())
    rows = []
    for m in MONTHS:
        name = f"{s}USDT-15m-{m}.zip"
        f = KL / f"{s}USDT" / name
        if man[name] is None:
            continue
        if hashlib.sha256(f.read_bytes()).hexdigest() != man[name]:
            raise SystemExit(f"REFUSED: {name} differs from its checksum")
        rows.append(_zip_csv(f, usecols=range(6), names=D.COLS))
    d = pd.concat(rows)
    d["date"] = pd.to_datetime(d.open_time.astype("int64"), unit="ms", utc=True)
    d = d.drop_duplicates("date").sort_values("date")[["date", "open", "high", "low", "close", "volume"]]
    return D._fill(d.astype({c: float for c in ("open", "high", "low", "close", "volume")}), "15min")


@lru_cache(maxsize=None)
def funding(s: str) -> pd.Series:
    d = pd.concat([_zip_csv(f, header=0, skiprows=0) for f in sorted((FU / f"{s}USDT").glob("*.zip"))])
    return pd.Series(d.last_funding_rate.to_numpy(float), index=pd.to_datetime(d.calc_time, unit="ms")).sort_index()


def _table(df: pd.DataFrame) -> tuple:
    """(bars, volume, dates, bb_width) with the repo's own indicators"""
    from research.clfstudy.data import populate
    from research.outcomes.table import _rolling_rvol_series

    x = populate(df)
    b = P.Bars(*(x[c].to_numpy(float) for c in ("open", "high", "low", "close")), atr=x.atr_pct_roll.fillna(0.0).to_numpy(float),
               rvol=_rolling_rvol_series(x.volume), gm=x.guard_metric.fillna(0.0).to_numpy(float))
    dates = pd.DatetimeIndex(x.date).tz_localize(None).to_numpy("datetime64[ns]")
    return b, x.volume.to_numpy(float), dates, x.bb_width.fillna(0.0).to_numpy(float)


@lru_cache(maxsize=None)
def perp(s: str) -> tuple:
    return _table(candles(s)[0])


@lru_cache(maxsize=None)
def spot(s: str) -> tuple:
    return _table(pd.read_feather(D.OUT_DIR / f"{s}_USDT-15m.feather"))


@lru_cache(maxsize=None)
def binanceus(s: str) -> tuple:
    d = pd.read_feather(D.DATA / "binanceus" / f"{s}_USDT-15m.feather")
    return _table(D._fill(d[d.date >= "2021-01-01"], "15min")[0])


# ---------------------------------------------------------------------------------------------------- book

def folds(cuts_of: str = "KN_G03") -> list[dict]:
    import importlib

    out = []
    for period in ("y22", "wf", "f15"):
        cls = f"NNNC_CS_ARO_{'KN_G03_' if cuts_of == 'KN_G03' else ''}" + {"y22": "Y22", "wf": "", "f15": "F15"}[period]
        cls = cls.rstrip("_")
        W = getattr(importlib.import_module(cls), cls).WIDTH_CUTS
        for f in json.loads((D.STRAT / "evaluation" / "folds" / f"plan_gl_cs_aro_{period}_1.json").read_text())["folds"]:
            a, z = pd.Timestamp(f["test_start"]), min(pd.Timestamp(f["test_end"]), END)
            era = {"y22": "y22", "f15": "f15"}.get(period) or ("early" if f["fold_id"] <= "f07" else "late")
            out.append({"id": f"{period}_{f['fold_id']}", "a": a, "z": z, "era": era, "cut": W[f["train_timerange"]]})
    return out


def exit_params(fee: float) -> tuple[ExitParams, float]:
    b = json.loads((D.STRAT / "research" / "rules_sandbox" / "books" / "cs_aro.json").read_text())["folds"]
    cfg = {json.dumps([f["exit_params"], f["roi"]], sort_keys=True) for f in b.values()}
    assert len(cfg) == 1
    e, roi = json.loads(cfg.pop())
    assert e["take_profit_atr_mult"] is None and e["stoploss_grace_hours"] == 24.0 and e["max_hold_days"] == 10
    return ExitParams(**{**e, "fee_per_side": fee}), roi


def mirror(b: P.Bars, lo: int, hi: int, px: float) -> P.Bars:
    """bars lo..hi reflected about px: a short from px has exactly the return of a long on these"""
    s = slice(lo, hi + 1)
    return P.Bars(open=2 * px - b.open[s], high=2 * px - b.low[s], low=2 * px - b.high[s], close=2 * px - b.close[s],
                  atr=b.atr[s], rvol=b.rvol[s], gm=-b.gm[s])


class Exits(dict):
    """R.run's exit memo, filled on demand with the mirrored replay"""

    def __init__(self, bars, sup, ends, params, roi):
        self.a = bars, sup, ends, params, roi

    def get(self, key, default=None):
        bars, sup, ends, params, roi = self.a
        p, e = key
        b, end = bars[p], ends[p]
        lo, hi = e - 1, min(end, e + 970)          # the 10-day rule closes every trade inside this window
        m = mirror(b, lo, hi, float(b.open[e]))
        x = P.replay(m, 1, float(b.open[e]), params, roi=roi, roi_suppressed={k - lo for k in sup[p]}, end=hi - lo)
        return P.Exit(x.idx + lo, x.price, x.profit, x.reason)


def signals(t: tuple, cut: float, side: str, any_side: bool = False) -> np.ndarray:
    b, _, _, bw = t
    gm = -b.gm if side == "short" else b.gm
    return (bw > WIDTH) & (bw >= cut) & ((gm < GUARD) | any_side)


@lru_cache(maxsize=None)
def _bear() -> frozenset:
    import _crash_hold as CH

    return frozenset(CH.bear_sets()["sma200"])


def run_fold(f: dict, side: str, arm: str = "M", tab=perp, seed: int | None = None, any_side: bool = False) -> pd.DataFrame:
    params, roi = exit_params(TAKER if tab is perp else 0.001)
    rng = np.random.default_rng([106, seed]) if seed is not None else None
    n = int((f["z"] - f["a"]) / BAR)
    off = int(rng.integers(96, n - 96)) if rng is not None and not any_side else 0
    pairs, starts, ends, sup, bars = {}, {}, {}, {}, {}
    for s in SYMS:
        t = tab(s)
        b, vol, dates, _ = t
        i0 = int(np.searchsorted(dates, f["a"].to_datetime64()))
        i1 = int(np.searchsorted(dates, f["z"].to_datetime64())) - 1
        if i1 - i0 < n - 1:
            raise SystemExit(f"REFUSED: {s} does not cover {f['id']}")
        w = np.arange(i0 - 1, i1)                 # signal bars whose next open is inside the window
        m = signals(t, f["cut"], side)[w]
        if off:
            m = np.roll(m, off)
        elif any_side and seed is not None:       # same number of signal bars, drawn from wide-band bars of either side
            pool = np.flatnonzero(signals(t, f["cut"], side, True)[w])
            k = int(m.sum())
            m = np.zeros(len(w), bool)
            m[rng.choice(pool, k, replace=False)] = True
        sig = w[m]
        weight = {}
        if arm == "M25":
            weight = {int(i): 0.25 for i in sig if pd.Timestamp(dates[i + 1]).date() not in _bear()}
        pairs[s] = R.PairInput(b, vol, dates, sig, weight, ticks=np.zeros(len(dates)))
        starts[s], ends[s], bars[s] = i0, i1, b
        sup[s] = frozenset((sig + 1).tolist())
    memo = Exits(bars, sup, ends, params, roi) if side == "short" else None
    res = R.run(pairs, list(SYMS), starts, ends, params, roi, memo=memo)
    rows = [{"pair": x.pair, "open_date": pd.Timestamp(x.open_date), "close_date": pd.Timestamp(x.close_date), "open_rate": x.open_rate,
             "close_rate": 2 * x.open_rate - x.close_rate if side == "short" else x.close_rate, "stake": x.stake,
             "ratio": x.profit_ratio, "reason": x.exit_reason} for x in res.trades]
    d = pd.DataFrame(rows, columns=["pair", "open_date", "close_date", "open_rate", "close_rate", "stake", "ratio", "reason"])
    return d.assign(fold=f["id"], era=f["era"])


def price(d: pd.DataFrame, side: str) -> pd.DataFrame:
    """gross, cost (1 bp and 3 bp spread), funding received, net: USD on the futures account"""
    sgn = -1 if side == "short" else 1
    r = d.close_rate / d.open_rate
    fund = np.zeros(len(d))
    for s, g in d.groupby("pair"):
        F, (b, _, dates, _) = funding(s), perp(s)
        px = b.open[np.clip(np.searchsorted(dates, F.index.to_numpy("datetime64[ns]"), "right") - 1, 0, None)]
        cum = np.concatenate([[0.0], np.cumsum(F.to_numpy() * px)])
        t = F.index.floor("1min").to_numpy("datetime64[ns]")
        i, j = (np.searchsorted(t, g[c].to_numpy("datetime64[ns]"), "right") for c in ("open_date", "close_date"))
        fund[d.index.get_indexer(g.index)] = -sgn * (cum[j] - cum[i]) / g.open_rate.to_numpy()
    d = d.assign(gross=d.stake * sgn * (r - 1), funding=d.stake * fund)
    for k, sp in (("cost", SPREAD), ("cost3", 3 * SPREAD)):
        d[k] = d.stake * (1 + r) * (TAKER + sp)
    return d.assign(net=d.gross - d.cost + d.funding, net3=d.gross - d.cost3 + d.funding, net_nofund=d.gross - d.cost)


def book(side: str, arm: str = "M", eras=None, **k) -> pd.DataFrame:
    x = pd.concat([run_fold(f, side, arm, **k) for f in folds() if eras is None or f["era"] in eras], ignore_index=True)
    return price(x, side)


# ---------------------------------------------------------------------------------------------------- checks

def _reflect_test() -> float:
    """a random walk traded long by the engine, and the same walk reflected about the entry traded short"""
    params, roi = exit_params(TAKER)
    worst = 0.0
    for seed in range(200):
        g = np.random.default_rng(seed)
        c = 100 * np.exp(np.cumsum(g.normal(0, 0.006, 1200)))
        o = np.concatenate([[100.0], c[:-1]])
        hi, lo = np.maximum(o, c) * (1 + g.random(1200) * .004), np.minimum(o, c) * (1 - g.random(1200) * .004)
        b = P.Bars(o, hi, lo, c, np.full(1200, .012), np.full(1200, 1.0), g.uniform(-1, 1, 1200))
        long = P.replay(b, 1, o[1], params, roi=roi, roi_suppressed=frozenset(), end=1199)
        short = Exits({"X": mirror(b, 0, 1199, o[1])}, {"X": frozenset()}, {"X": 1199}, params, roi).get(("X", 1))
        if (long.idx, long.reason) != (short.idx, short.reason):
            return 1.0
        worst = max(worst, abs(long.profit - short.profit))
    return worst


def _engine(name: str, tab) -> dict:
    """the engine run long against a recorded freqtrade run of cs_aro, seed 1"""
    ref = RO.M1.trades(name)
    ref["open_date"], ref["close_date"] = (pd.to_datetime(ref[c], utc=True).dt.tz_localize(None).dt.floor("15min") for c in ("open_date", "close_date"))
    mine = pd.concat([run_fold(f, "long", tab=tab) for f in folds("cs_aro") if f["era"] in ("early", "late")])
    mine["pair"] = mine.pair + "/USDT"
    j = ref.merge(mine, on=["pair", "open_date"], suffixes=("", "_m"))
    return {"recorded": len(ref), "mine": len(mine), "entries_kept": round(len(j) / len(ref), 4),
            "exits_within_a_bar": round(float(((j.close_date - j.close_date_m).abs() <= BAR).mean()), 4),
            "return_corr": round(float((j.profit_abs.astype(float) / j.stake_amount.astype(float)).corr(j.ratio)), 4)}


def check() -> int:
    r: dict = {"data": {}, "lookahead": {}}
    for s in SYMS:
        d, miss = candles(s)
        sp = pd.read_feather(D.OUT_DIR / f"{s}_USDT-15m.feather")
        j = d.set_index(pd.to_datetime(d.date, utc=True)).close.to_frame("p").join(sp.set_index(pd.to_datetime(sp.date, utc=True)).close, how="inner")
        r["data"][s] = {"first": str(d.date.min()), "last": str(d.date.max()), "missing_share": round(miss / len(d), 5),
                        "median_gap_to_spot": round(float((j.p / j.close - 1).abs().median()), 5),
                        "funding": [str(funding(s).index.min()), str(funding(s).index.max()), len(funding(s))]}
        full, ok = perp(s), True
        for q in (0.35, 0.6, 0.9):
            n = int(len(d) * q)
            b, _, _, bw = _table(d.iloc[:n].reset_index(drop=True))
            ok &= bool(np.allclose(b.gm[-500:], full[0].gm[n - 500:n], atol=1e-9) and np.allclose(bw[-500:], full[3][n - 500:n], atol=1e-9)
                       and np.allclose(b.atr[-500:], full[0].atr[n - 500:n], atol=1e-9))
        r["lookahead"][s] = ok
    r["engine"] = _engine("src_gl_cs_aro_wf_1", binanceus)              # like for like: a 15-minute run (amendment 1)
    r["engine_vs_1m_run"] = _engine("gl_cs_aro_wf_1", spot)             # reported only
    r["reflection_max_error"] = _reflect_test()
    # counts only: no short P&L is read here
    r["short_trades"] = {f["id"]: len(run_fold(f, "short")) for f in folds()}
    e = r["engine"]
    r["pass"] = bool(all(v["missing_share"] <= .005 and v["median_gap_to_spot"] <= .005 for v in r["data"].values())
                     and all(r["lookahead"].values()) and e["entries_kept"] >= .95 and e["exits_within_a_bar"] >= .95
                     and e["return_corr"] >= .99 and r["reflection_max_error"] < 1e-9)
    (OUT / "instrument.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0 if r["pass"] else 1


# ---------------------------------------------------------------------------------------------------- verdict

def _dd(d: pd.DataFrame, c: str = "net") -> float:
    eq = WALLET + np.concatenate([[0.0], np.cumsum(d.sort_values("close_date")[c].to_numpy())])
    return round(float(100 * (1 - eq / np.maximum.accumulate(eq)).max()), 2)


def _pct(d: pd.DataFrame, c: str = "net") -> dict:
    y = {**YEARS, "y22": 1.0, "f15": 1.0}          # %/yr in the halves, totals for 2022 and f15
    return {e: round(100 * float(d.loc[d.era == e, c].sum()) / WALLET / y[e], 2) for e in y if (d.era == e).any()}


def _summary(d: pd.DataFrame) -> dict:
    top = {e: g.net.nlargest(5).index for e, g in d.groupby("era")}
    return {"net": _pct(d), "gross": _pct(d, "gross"), "cost": _pct(d, "cost"), "funding": _pct(d, "funding"), "net_3bp": _pct(d, "net3"),
            "net_no_funding": _pct(d, "net_nofund"), "net_without_5_best": _pct(d.drop(np.concatenate(list(top.values())))),
            "trades": d.groupby("era").size().to_dict(), "win_share": d.groupby("era").net.apply(lambda v: round(float((v > 0).mean()), 3)).to_dict(),
            "dd_2022": _dd(d[d.era == "y22"]), "dd_2023_26": _dd(d[d.era.isin(["early", "late"])]),
            "by_fold_pct": (d.groupby("fold").net.sum() / WALLET * 100).round(2).to_dict(),
            "by_coin_pct": {e: (g.groupby("pair").net.sum() / WALLET * 100).round(2).to_dict() for e, g in d.groupby("era")},
            "by_reason": {e: g.groupby("reason").net.agg(["size", "sum"]).round(0).T.to_dict() for e, g in d.groupby("era")}}


def _warm() -> None:
    for s in SYMS:
        perp(s)


def _pool() -> ProcessPoolExecutor:
    """fresh processes (macOS kills forked copies of a threaded parent); a worker that dies raises instead of hanging"""
    return ProcessPoolExecutor(8, mp_context=get_context("spawn"), initializer=_warm)


def _probe(k: int) -> tuple:
    """what a worker sees: its price tables, fold cuts and bear days, and the made-up walks of _reflect_test; no P&L"""
    h = hashlib.sha256()
    for s in SYMS:
        b, vol, dates, bw = perp(s)
        for x in (b.open, b.high, b.low, b.close, b.atr, b.rvol, b.gm, vol, dates, bw):
            h.update(np.ascontiguousarray(x).tobytes())
    h.update(repr([(f["id"], f["cut"]) for f in folds()] + sorted(map(str, _bear()))).encode())
    return h.hexdigest(), _reflect_test()


def workers() -> int:
    with _pool() as pool:
        got = list(pool.map(_probe, range(16)))
    ok = set(got) == {_probe(0)} and got[0][1] < 1e-9
    print("workers", len(got), "jobs back, same tables and engine as the parent:", ok)
    return 0 if ok else 1


def _pl(a) -> dict:
    arm, seed, any_side = a
    return _pct(book("short", arm, ("early", "late", "y22"), seed=seed, any_side=any_side))


def _long(seed: int) -> pd.DataFrame:
    out = []
    for period in ("wf", "y22"):
        t = RO.M1.trades(RO.B.rid("he2s25", period, seed))
        out.append(pd.DataFrame({"era": t.era if period == "wf" else "y22", "net": RO.net_global(t, True).astype(float),
                                 "stake": t.stake_amount.astype(float),
                                 **{c: pd.to_datetime(t[c], utc=True).dt.tz_localize(None) for c in ("open_date", "close_date")}}))
    return pd.concat(out, ignore_index=True)


def _peak(d: pd.DataFrame) -> float:
    e = pd.concat([pd.Series(d.stake.to_numpy(), d.open_date), pd.Series(-d.stake.to_numpy(), d.close_date)])
    return round(float(e.groupby(level=0).sum().sort_index().cumsum().max()), 0)


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    res: dict = {"basis": "%/yr of a 10,000 wallet in the halves, totals for 2022 and f15 (to 2026-11-30); Binance USD-M, taker 0.05 %, 1 bp spread, funding",
                 "arms": {}}
    with _pool() as pool:
        for arm in ARMS:
            d = book("short", arm)
            r = _summary(d)
            pl = pd.DataFrame(list(pool.map(_pl, [(arm, k, False) for k in range(N_PL)])))
            r["placebo_beaten"] = {e: int((pl[e] < r["net"][e]).sum()) for e in pl}
            r["placebo_10_50_90"] = {e: [round(float(q), 2) for q in pl[e].quantile([.1, .5, .9])] for e in pl}
            ws = pd.DataFrame(list(pool.map(_pl, [(arm, k, True) for k in range(N_PL)])))
            r["same_width_any_side"] = {"beaten": {e: int((ws[e] < r["net"][e]).sum()) for e in ws},
                                        "10_50_90": {e: [round(float(q), 2) for q in ws[e].quantile([.1, .5, .9])] for e in ws}}
            r["together"] = {}
            for s in (1, 2):
                L = _long(s)
                T = pd.concat([L, d[d.era != "f15"]], ignore_index=True)
                wf = ["early", "late"]
                r["together"][s] = {"long": _pct(L), "both": _pct(T), "dd22": [_dd(L[L.era == "y22"]), _dd(T[T.era == "y22"])],
                                    "dd2326": [_dd(L[L.era.isin(wf)]), _dd(T[T.era.isin(wf)])], "peak_usd": [_peak(L), _peak(T)]}
            n, b = r["net"], r["placebo_beaten"]
            c = {"a_halves": n["early"] > 0 and n["late"] > 0, "a_2022": n["y22"] > 0, "b_placebos": min(b["early"], b["late"]) >= 90,
                 "c_together": all(x["both"]["y22"] > x["long"]["y22"] and x["dd22"][1] <= x["dd22"][0] and x["dd2326"][1] <= x["dd2326"][0] + 2
                                   for x in r["together"].values())}
            r["conditions"], r["cash_floor"] = c, add_floor({"early": n["early"], "late": n["late"]}, basis=res["basis"])
            r["verdict"] = "EDGE" if all(c.values()) else "LEANS" if c["a_halves"] else "NO_EDGE"
            res["arms"][arm] = r
            print(arm, json.dumps(r, default=str))
    res["long_same_engine_futures"] = _summary(book("long"))
    sh = {}
    for f in folds():
        for s in SYMS:
            t = perp(s)
            w = (t[2] >= f["a"].to_datetime64()) & (t[2] < f["z"].to_datetime64())
            lo, st = signals(t, f["cut"], "long")[w], signals(t, f["cut"], "short")[w]
            a = sh.setdefault(f["era"], [0, 0, 0])
            a[0] += int(lo.sum()); a[1] += int(st.sum()); a[2] += int((lo & st).sum())  # noqa: E702
    res["signal_bars_long_short_both"] = sh
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print("long, same engine", json.dumps(res["long_same_engine_futures"]))
    print("signal bars", sh, {a: r["verdict"] for a, r in res["arms"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit({"fetch": fetch, "check": check, "workers": workers, "verdict": verdict}[sys.argv[1]]())
