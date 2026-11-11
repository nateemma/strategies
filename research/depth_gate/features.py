"""053: causal 15m depth features (preregistration.json), historical (UM bookDepth) and forward (binance.us record).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.features [--forward-only]

-> results/hist_depth.feather and results/live_depth.feather: date (bar close T) + per pair <ALT>_D1, <ALT>_D2,
   D3_mkt, D4_btc (historical only). Raw archives are parsed with zipfile / pandas only.
"""
from __future__ import annotations

import gzip
import json
import sys
import zipfile

import numpy as np
import pandas as pd

from research.depth_gate import common as C

TOL = pd.Timedelta(minutes=5)
WIN, MINP = 672, 288


def _read_zip(path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as fh:
            d = pd.read_csv(fh)
    d = d[d["percentage"].isin([-1, 1])]
    w = d.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
    w = w.rename(columns={-1: "bid", 1: "ask"}).reset_index()
    w["timestamp"] = pd.to_datetime(w["timestamp"], utc=True)
    return w


def snapshots_hist(sym: str) -> pd.DataFrame:
    files = sorted((C.BOOK / sym).glob(f"{sym}-bookDepth-*.zip"))
    parts = []
    for f in files:
        try:
            parts.append(_read_zip(f))
        except (zipfile.BadZipFile, KeyError, ValueError):
            continue
    return pd.concat(parts).dropna().sort_values("timestamp").drop_duplicates("timestamp")


def snapshots_live() -> dict:
    rows = {}
    for f in sorted(C.LIVE.glob("depth-*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("trigger") != "schedule" or not d.get("bids") or not d.get("asks"):
                    continue
                bid = sum(p * q for p, q in d["bids"])
                ask = sum(p * q for p, q in d["asks"])
                rows.setdefault(d["pair"].replace("/", ""), []).append((d["time"], bid, ask))
    out = {}
    for sym, r in rows.items():
        df = pd.DataFrame(r, columns=["timestamp", "bid", "ask"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        out[sym] = df.sort_values("timestamp").drop_duplicates("timestamp")
    return out


def to_bars(snap: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Last snapshot with T - 5 min <= ts <= T at each bar close T."""
    g = pd.DataFrame({"date": grid.as_unit("ns")})
    s = snap.assign(timestamp=snap["timestamp"].dt.as_unit("ns"))
    m = pd.merge_asof(g, s, left_on="date", right_on="timestamp", direction="backward", tolerance=TOL)
    return m.set_index("date")[["bid", "ask"]]


def pair_features(b: pd.DataFrame) -> pd.DataFrame:
    tot = np.log(b["bid"] + b["ask"])
    med = tot.shift(1).rolling(WIN, min_periods=MINP).median()          # excludes bar T
    return pd.DataFrame({"D1": tot - med, "D2": b["bid"] / (b["bid"] + b["ask"])}, index=b.index)


def build(snaps: dict, grid: pd.DatetimeIndex, btc: bool) -> pd.DataFrame:
    out = pd.DataFrame(index=grid.as_unit("ns"))
    for sym, s in snaps.items():
        f = pair_features(to_bars(s, grid))
        if sym == "BTCUSDT":
            out["D4_btc"] = f["D1"]
            continue
        out[f"{sym[:-4]}_D1"], out[f"{sym[:-4]}_D2"] = f["D1"], f["D2"]
    d1 = out[[c for c in out.columns if c.endswith("_D1")]]
    out["D3_mkt"] = d1.median(axis=1).where(d1.notna().sum(axis=1) >= 6)
    if not btc:
        out = out.drop(columns=["D4_btc"], errors="ignore")
    return out.reset_index(names="date")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    C.RESULTS.mkdir(exist_ok=True)
    if "--forward-only" not in argv:
        grid = pd.date_range(f"{C.FIRST_DAY}", f"{C.LAST_DAY} 23:45", freq="15min", tz="UTC")
        snaps = {}
        for sym in C.SYMS:
            snaps[sym] = snapshots_hist(sym)
            print(sym, len(snaps[sym]), flush=True)
        h = build(snaps, grid, btc=True)
        h.to_feather(C.RESULTS / "hist_depth.feather")
        print("hist", h.shape, h.drop(columns="date").notna().mean().round(3).to_dict())
    live = snapshots_live()
    grid = pd.date_range(C.LIVE_START, pd.Timestamp.now(tz="UTC").floor("15min"), freq="15min")
    lv = build(live, grid, btc=False)
    lv.to_feather(C.RESULTS / "live_depth.feather")
    print("live", lv.shape, lv.drop(columns="date").notna().mean().round(3).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
