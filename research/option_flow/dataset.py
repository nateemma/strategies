"""076: option-flow features on the 15m grid from raw Deribit trades, plus a truncation test.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.option_flow.dataset [--truncation 20]

Trades are summed into 15m buckets stamped b (trades with b <= ts < b + 15m, all known at b + 15m). Grid row t uses
buckets b <= t, i.e. trades with ts < t + 15m; features are trailing 24 h (96 buckets).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from research.option_flow import common as C

BAR = pd.Timedelta(minutes=15)
DAY = 96
SUMS = ("put", "call", "put_buy", "put_sell", "p_iv", "p_amt", "p_n", "c_iv", "c_amt", "c_n")


def _one(p) -> pd.DataFrame:
    d = pd.read_parquet(p)
    ts = pd.to_datetime(d["timestamp"], unit="ms", utc=True)
    parts = d["instrument_name"].str.split("-", expand=True)
    exp = pd.to_datetime(parts[1], format="%d%b%y", utc=True) + pd.Timedelta(hours=8)
    k, put = parts[2].astype(float), parts[3] == "P"
    a = d["amount"].astype(float)
    dte = (exp - ts).dt.total_seconds() / 86400
    m = k / d["index_price"].astype(float)
    tenor = (dte >= 7) & (dte <= 45)
    otp = put & tenor & m.between(0.85, 0.95)
    otc = ~put & tenor & m.between(1.05, 1.15)
    iv = d["iv"].astype(float)
    f = pd.DataFrame({"b": ts.dt.floor(BAR), "put": a.where(put, 0), "call": a.where(~put, 0),
                      "put_buy": a.where(put & (d["direction"] == "buy"), 0),
                      "put_sell": a.where(put & (d["direction"] == "sell"), 0),
                      "p_iv": (a * iv).where(otp, 0), "p_amt": a.where(otp, 0), "p_n": otp.astype(int),
                      "c_iv": (a * iv).where(otc, 0), "c_amt": a.where(otc, 0), "c_n": otc.astype(int)})
    return f.groupby("b").sum()


def buckets() -> pd.DataFrame:
    files = sorted(C.RAW.glob("*.parquet"))
    return pd.concat([_one(p) for p in files]).groupby(level=0).sum().sort_index()


def build(bk: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    r = bk.reindex(dates).fillna(0.0).rolling(DAY, min_periods=DAY).sum()
    have = bk.reindex(dates).notna().any(axis=1).astype(float).rolling(DAY, min_periods=DAY).sum() > 0
    out = pd.DataFrame(index=dates)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["pcr"] = np.log(r["put"] / r["call"]).where(have & (r["put"] > 0) & (r["call"] > 0))
        out["put_buy"] = ((r["put_buy"] - r["put_sell"]) / r["put"]).where(have & (r["put"] > 0))
        out["skew"] = (r["p_iv"] / r["p_amt"] - r["c_iv"] / r["c_amt"]).where((r["p_n"] >= 5) & (r["c_n"] >= 5))
    for c in C.FEATURES:
        x = out[c]
        mu = x.rolling(90 * DAY, min_periods=10 * DAY).mean()
        sd = x.rolling(90 * DAY, min_periods=10 * DAY).std()
        out[f"{c}_z90"] = (x - mu) / sd.where(sd > 0)
    return out


def grid(end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(C.FIRST, end, freq=BAR, inclusive="left")


def truncation_test(bk, full, n) -> dict:
    rng = np.random.default_rng(C.SEED)
    lo = full.index.get_loc(C.FIRST + pd.Timedelta(days=15))
    cuts = sorted(full.index[rng.integers(lo, len(full) - 1, n)])
    bad = []
    for cut in cuts:
        dates = full.index[full.index <= cut]
        a, b = build(bk[bk.index <= cut], dates).to_numpy(float), full.loc[dates].to_numpy(float)
        same = np.isclose(a, b, rtol=1e-9, atol=1e-12) | (np.isnan(a) & np.isnan(b))
        if not same.all():
            bad.append({"cut": str(cut), "columns": [full.columns[j] for j in np.where(~same.all(axis=0))[0]]})
    return {"cuts": [str(c) for c in cuts], "violations": bad, "pass": not bad,
            "note": "bucket table truncated at b <= cut (= every trade with ts < cut + 15m)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truncation", type=int, default=20)
    a = ap.parse_args(argv)
    bk = buckets()
    C.RESULTS.mkdir(exist_ok=True)
    bk.reset_index(names="b").to_feather(C.BUCKETS)
    reg = build(bk, grid(bk.index.max() + BAR))
    reg.reset_index(names="date").to_feather(C.REGIME)
    tru = truncation_test(bk, reg, a.truncation)
    C.write_json(C.RESULTS / "truncation.json", tru)
    print("buckets", bk.shape, bk.index.min(), bk.index.max(), "regime", reg.shape,
          "truncation", "PASS" if tru["pass"] else f"FAIL {tru['violations'][:3]}")
    return 0 if tru["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
