"""051 US1: one causal market-regime table on the 15-minute grid (plan.md, "Design").

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonprice_gate.dataset [--truncation 20]

A row is stamped at the bar's OPEN (freqtrade convention); every value is known at the bar CLOSE (date + 15m):
  - klines (premium, global spot): the same-open-stamp row;
  - 5-min metrics: the last snapshot with create_time + 5 min <= close, at most 60 min old (035's rule);
  - funding: the last settlement with calc_time <= close, as a rate per 8 h;
  - a daily value dated D (F&G, stablecoins, macro close): from D+1 00:00 UTC.
Market columns are medians over the alts with data, requiring >= 6 alts. Transforms are trailing only:
z90 (90 d mean / std, >= 10 d of data) and r365 (trailing 365 d percentile rank, >= 30 d), on the grid.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from research.new_inputs import fetch as F035
from research.new_inputs import sources as S
from research.nonprice_gate import common as C

BAR = pd.Timedelta(minutes=15)
DAY = 96
MIN_ALTS = 6
RAW_COLS = ("fund_alt", "fund_btc", "basis_alt", "oi7_alt", "ls_alt", "taker_alt", "spot_taker_alt",
            "fng", "stable30", "spx_ma200", "vix", "dxy252")


# ---------------------------------------------------------------- loading (untrusted files: parsed, never executed)
def _zips(source: str, sym: str, ok: set) -> list:
    d = C.EXTERNAL / source / sym
    return [z for z in sorted(d.glob("*.zip")) if str(z) in ok] if d.is_dir() else []


def _cat(frames, key):
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=[key])
    df = S.dedupe(pd.concat(frames, ignore_index=True), key)
    df[key] = pd.DatetimeIndex(df[key]).as_unit("ns")          # one time unit for every merge key
    return df


def _funding(z) -> pd.DataFrame:
    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        df = pd.read_csv(io.BytesIO(zf.read(names[0])))
    df["calc_time"] = S.to_utc(df["calc_time"])
    df["rate8"] = pd.to_numeric(df["last_funding_rate"], errors="coerce") * 8.0 / df["funding_interval_hours"]
    return df[["calc_time", "rate8"]]


def _yahoo(name: str) -> pd.Series:
    r = json.loads((C.DAILY / name).read_text())["chart"]["result"][0]
    tz = r["meta"]["exchangeTimezoneName"]
    d = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(tz).normalize().tz_localize(None)
    s = pd.Series(r["indicators"]["quote"][0]["close"], index=pd.DatetimeIndex(d).tz_localize("UTC"), dtype=float)
    return s[~s.index.duplicated(keep="last")].dropna().sort_index()


def load_raw() -> dict:
    ok = F035.verified_paths()
    alts = [f"{a}USDT" for a in C.ALTS]
    raw = {"premium": {s: _cat([S.read_klines_zip(z) for z in _zips("um_premium", s, ok)], "open_time") for s in alts},
           "spot": {s: _cat([S.read_klines_zip(z) for z in _zips("global_spot", s, ok)], "open_time") for s in alts},
           "metrics": {s: _cat([S.read_metrics_zip(z) for z in _zips("um_metrics", s, ok)], "create_time") for s in alts},
           "funding": {s: _cat([_funding(z) for z in _zips("um_funding", s, ok)], "calc_time")
                       for s in alts + ["BTCUSDT"]}}
    fng = json.loads((C.DAILY / "fng.json").read_text())["data"]
    raw["fng"] = pd.Series([float(x["value"]) for x in fng],
                           index=pd.to_datetime([int(x["timestamp"]) for x in fng], unit="s", utc=True)).sort_index()
    st = json.loads((C.DAILY / "stablecoins.json").read_text())
    raw["stable"] = pd.Series([float(x["totalCirculatingUSD"].get("peggedUSD", np.nan)) for x in st],
                              index=pd.to_datetime([int(x["date"]) for x in st], unit="s", utc=True)).sort_index()
    raw["spx"], raw["vix"], raw["dxy"] = _yahoo("spx.json"), _yahoo("vix.json"), _yahoo("dxy.json")
    return raw


def truncate(raw: dict, cut: pd.Timestamp) -> dict:
    """Only what is known by the close of bar `cut`."""
    close = cut + BAR
    out = {"premium": {s: S.truncate_klines(f, cut) for s, f in raw["premium"].items()},
           "spot": {s: S.truncate_klines(f, cut) for s, f in raw["spot"].items()},
           "metrics": {s: S.truncate_snapshots(f, cut) if len(f) else f for s, f in raw["metrics"].items()},
           "funding": {s: f[f["calc_time"] <= close] for s, f in raw["funding"].items()}}
    for k in ("fng", "stable", "spx", "vix", "dxy"):
        s = raw[k]
        out[k] = s[s.index + pd.Timedelta(days=1) <= close]
    return out


# ---------------------------------------------------------------- building
def grid(end: pd.Timestamp = C.GRID_END) -> pd.DatetimeIndex:
    return pd.date_range(C.GRID_START, end, freq=BAR, inclusive="left").as_unit("ns")


def _median(cols: dict) -> pd.Series:
    df = pd.DataFrame(cols)
    return df.median(axis=1, skipna=True).where(df.notna().sum(axis=1) >= MIN_ALTS)


def _asof(times: pd.Series, vals: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    if not len(times):
        return pd.Series(np.nan, index=dates)
    right = pd.DataFrame({"t": pd.DatetimeIndex(times).as_unit("ns"), "v": vals.to_numpy(float)}).sort_values("t")
    left = pd.DataFrame({"c": (dates + BAR).as_unit("ns")})
    m = pd.merge_asof(left, right, left_on="c", right_on="t", direction="backward")
    return pd.Series(m["v"].to_numpy(), index=dates)


def _daily(s: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Value dated D usable from D+1 00:00 UTC."""
    return _asof(pd.Series(s.index + pd.Timedelta(days=1)), s, dates)


def build(raw: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    fund, basis, oi7, ls, tk, sp = {}, {}, {}, {}, {}, {}
    for s in raw["premium"]:
        f = raw["funding"][s]
        fund[s] = _asof(f["calc_time"], f["rate8"], dates)
        p = raw["premium"][s]
        pc = S.align_kline(p, dates, ["close"])["close"] if len(p) else pd.Series(np.nan, index=dates)
        basis[s] = pc.rolling(DAY, min_periods=DAY // 2).mean()
        m = raw["metrics"][s]
        if len(m):
            a = S.align_snapshots(m, dates, ["sum_open_interest", "count_long_short_ratio",
                                             "sum_taker_long_short_vol_ratio"])
            oi = np.log(a["sum_open_interest"].where(a["sum_open_interest"] > 0))
            oi7[s] = oi - oi.shift(7 * DAY)
            ls[s] = a["count_long_short_ratio"]
            tr = np.log(a["sum_taker_long_short_vol_ratio"].where(a["sum_taker_long_short_vol_ratio"] > 0))
            tk[s] = tr.rolling(DAY, min_periods=DAY // 2).mean()
        g = raw["spot"][s]
        if len(g):
            k = S.align_kline(g, dates, ["volume", "taker_buy_base"])
            sp[s] = (k["taker_buy_base"].rolling(DAY, min_periods=DAY // 2).sum()
                     / k["volume"].rolling(DAY, min_periods=DAY // 2).sum())
    fb = raw["funding"]["BTCUSDT"]
    out = pd.DataFrame(index=dates)
    out["fund_alt"], out["fund_btc"] = _median(fund), _asof(fb["calc_time"], fb["rate8"], dates)
    out["basis_alt"], out["oi7_alt"], out["ls_alt"] = _median(basis), _median(oi7), _median(ls)
    out["taker_alt"], out["spot_taker_alt"] = _median(tk), _median(sp)
    out["fng"] = _daily(raw["fng"], dates)
    st = raw["stable"].where(raw["stable"] > 0)
    st = st.asfreq("D")                                 # calendar days; a missing day stays NaN
    out["stable30"] = _daily(np.log(st / st.shift(30)).dropna(), dates)
    spx, vix, dxy = raw["spx"], raw["vix"], raw["dxy"]
    out["spx_ma200"] = _daily(np.log(spx / spx.rolling(200, min_periods=200).mean()).dropna(), dates)
    out["vix"] = _daily(vix, dates)
    out["dxy252"] = _daily(np.log(dxy / dxy.shift(252)).dropna(), dates)
    for c in RAW_COLS:
        x = out[c]
        mu = x.rolling(90 * DAY, min_periods=10 * DAY).mean()
        sd = x.rolling(90 * DAY, min_periods=10 * DAY).std()
        out[f"{c}_z90"] = (x - mu) / sd.where(sd > 0)
        out[f"{c}_r365"] = x.rolling(365 * DAY, min_periods=30 * DAY).rank(pct=True)
    return out


# ---------------------------------------------------------------- coverage and truncation
def coverage(reg: pd.DataFrame) -> dict:
    tr = pd.read_feather(C.TRADES)
    sig = pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True))
    at = reg.reindex(sig)
    out = {}
    for c in reg.columns:
        s = reg[c].dropna()
        out[c] = {"first": str(s.index.min()) if len(s) else None, "last": str(s.index.max()) if len(s) else None,
                  "missing_share": round(float(reg[c].isna().mean()), 4),
                  "trade_coverage": {e: round(float(at[c][(tr["era"] == e).to_numpy()].notna().mean()), 4)
                                     for e in C.ERAS}}
    return out


def truncation_test(raw: dict, full: pd.DataFrame, n: int, seed: int = C.SEED) -> dict:
    """Rebuild from raw data cut at n random bars; every row <= cut must equal the full build (stronger than
    checking the cut row only). Rows near the grid start are skipped by the draw (cuts from 2021-06)."""
    rng = np.random.default_rng(seed)
    lo, hi = full.index.get_loc(pd.Timestamp("2021-06-01", tz="UTC")), len(full) - 1
    cuts = sorted(full.index[rng.integers(lo, hi, n)])
    bad = []
    for cut in cuts:
        dates = full.index[full.index <= cut]
        part = build(truncate(raw, cut), dates)
        a, b = part.to_numpy(float), full.loc[dates].to_numpy(float)
        same = (np.isclose(a, b, rtol=1e-9, atol=1e-12) | (np.isnan(a) & np.isnan(b)))
        if not same.all():
            cols = [full.columns[j] for j in np.where(~same.all(axis=0))[0]]
            bad.append({"cut": str(cut), "columns": cols})
    return {"cuts": [str(c) for c in cuts], "violations": bad, "pass": not bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truncation", type=int, default=0)
    a = ap.parse_args(argv)
    if C.busy():
        print("REFUSED: a freqtrade job is running:", C.busy())
        return 2
    t0 = time.time()
    raw = load_raw()
    reg = build(raw, grid())
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    reg.reset_index(names="date").to_feather(C.REGIME)
    C.write_json(C.RESULTS / "coverage.json", coverage(reg))
    print(f"regime {reg.shape} in {time.time() - t0:.0f}s", flush=True)
    if a.truncation:
        r = truncation_test(raw, reg, a.truncation)
        C.write_json(C.RESULTS / "truncation.json", r)
        print("truncation pass", r["pass"], r["violations"][:3], f"{time.time() - t0:.0f}s")
        return 0 if r["pass"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
