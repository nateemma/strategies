"""075: causal DVOL regime table on 051's 15m grid, plus a truncation test.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.dvol_gate.dataset [--truncation 20]

Hourly rows stamped h (open) are known at h + 1h; grid row t takes the last row with h + 1h <= t + 15m (051 _asof).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from research.dvol_gate import common as C
from research.nonprice_gate.dataset import DAY, _asof, grid

H = pd.Timedelta(hours=1)


def load_raw() -> dict:
    man = json.loads(C.MANIFEST.read_text())
    p = C.DVOL_DIR / "BTC_dvol_1h.csv"
    if hashlib.sha256(p.read_bytes()).hexdigest() != man[str(p)]["sha256"]:
        raise SystemExit(f"{p} does not match manifest_075.json")
    dv = pd.read_csv(p)
    dv["ts"] = pd.to_datetime(dv["ts"], utc=True)
    bt = pd.read_feather(C.BTC_1H)[["date", "close"]]
    bt["date"] = pd.to_datetime(bt["date"], utc=True)
    return {"dvol": dv[["ts", "close"]], "btc": bt}


def truncate(raw: dict, cut: pd.Timestamp) -> dict:
    known = cut + pd.Timedelta(minutes=15)
    return {"dvol": raw["dvol"][raw["dvol"]["ts"] + H <= known], "btc": raw["btc"][raw["btc"]["date"] + H <= known]}


def build(raw: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    dv, bt = raw["dvol"], raw["btc"].set_index("date")["close"]
    bt = bt.asfreq("h")                                         # hourly calendar; a missing hour stays NaN
    lr = np.log(bt / bt.shift(1))
    rv = lr.rolling(30 * 24, min_periods=20 * 24).std() * np.sqrt(8760) * 100
    out = pd.DataFrame(index=dates)
    out["dvol"] = _asof(dv["ts"] + H, dv["close"], dates)
    out["rv30"] = _asof(pd.Series(rv.index + H), rv, dates)
    d7 = dv.set_index("ts")["close"].asfreq("h")
    d7 = np.log(d7 / d7.shift(7 * 24)).dropna()
    out["dvol7"] = _asof(pd.Series(d7.index + H), d7, dates)
    out["vrp"] = out["dvol"] - out["rv30"]
    for c in C.RAW_COLS:
        x = out[c]
        mu = x.rolling(90 * DAY, min_periods=10 * DAY).mean()
        sd = x.rolling(90 * DAY, min_periods=10 * DAY).std()
        out[f"{c}_z90"] = (x - mu) / sd.where(sd > 0)
        out[f"{c}_r365"] = x.rolling(365 * DAY, min_periods=30 * DAY).rank(pct=True)
    return out


def coverage(reg: pd.DataFrame) -> dict:
    tr = pd.read_feather(C.TRADES)
    at = reg.reindex(pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True)))
    return {c: {"first": str(reg[c].first_valid_index()),
                "trade_coverage": {e: round(float(at[c][(tr["era"] == e).to_numpy()].notna().mean()), 4)
                                   for e in C.ERAS}} for c in reg.columns}


def truncation_test(raw: dict, full: pd.DataFrame, n: int) -> dict:
    rng = np.random.default_rng(C.SEED)
    lo = full.index.get_loc(pd.Timestamp("2021-06-01", tz="UTC"))
    cuts = sorted(full.index[rng.integers(lo, len(full) - 1, n)])
    bad = []
    for cut in cuts:
        dates = full.index[full.index <= cut]
        a, b = build(truncate(raw, cut), dates).to_numpy(float), full.loc[dates].to_numpy(float)
        same = np.isclose(a, b, rtol=1e-9, atol=1e-12) | (np.isnan(a) & np.isnan(b))
        if not same.all():
            bad.append({"cut": str(cut), "columns": [full.columns[j] for j in np.where(~same.all(axis=0))[0]]})
    return {"cuts": [str(c) for c in cuts], "violations": bad, "pass": not bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truncation", type=int, default=20)
    a = ap.parse_args(argv)
    raw = load_raw()
    reg = build(raw, grid())
    C.RESULTS.mkdir(exist_ok=True)
    reg.reset_index(names="date").to_feather(C.REGIME)
    C.write_json(C.RESULTS / "coverage.json", coverage(reg))
    tru = truncation_test(raw, reg, a.truncation)
    C.write_json(C.RESULTS / "truncation.json", tru)
    print("regime", reg.shape, "truncation", "PASS" if tru["pass"] else f"FAIL {tru['violations'][:3]}")
    return 0 if tru["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
