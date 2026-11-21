"""059 addendum 1 (representation study): does raw8's normalisation lose information, and is there a better
representation of the same OHLCV? Two input sets, both compared with raw8 on identical bars (separate Holm family).

  raw8_plus  raw8 + what raw8 drops: long-window volume level (3-week z-scores of log volume and log dollar
             volume), the cross-pair liquidity level (log dollar volume itself), the close's log distance from its
             30-day mean, and explicit gap / zero-volume flags (raw8 fills both with 0).
  har        a multi-scale price-path representation (HAR-style): log returns over 1/4/16/64/256 bars, log realised
             volatility over 4/16/64/256, log Parkinson (high-low) volatility over 16/64/256, and rv16 / rv256.

Registered at CLI start (research/fld/__main__.py), not in builtin.py, so the 13 study sets' cache keys are
unchanged. The input cache key does not hash this file: after editing a builder, delete cache/inputs/<name>__*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.fld.registry import INPUT_SETS, register_input_set

ADDENDUM_SETS = ("raw8_plus", "har")
_LONG = 2016                      # 3 weeks of 15m bars
_MONTH = 2880                     # 30 days


def _raw8(px: pd.DataFrame) -> pd.DataFrame:
    import sys

    from research.fld import runner as R

    if str(R.STRAT / "NNNC") not in sys.path:
        sys.path.insert(0, str(R.STRAT / "NNNC"))
    from _raw8_features import RAW8_COLUMNS, add_raw8_features

    return add_raw8_features(px[["date", "open", "high", "low", "close", "volume"]])[["date"] + RAW8_COLUMNS]


def _z(x: pd.Series, n: int) -> pd.Series:
    return (x - x.rolling(n, min_periods=n).mean()) / x.rolling(n, min_periods=n).std()


def raw8_plus(pair: str, px: pd.DataFrame) -> pd.DataFrame:
    f = _raw8(px)
    c, v = px["close"].astype(float), px["volume"].astype(float)
    lv, ldv = np.log(v + 1.0), np.log(c * v + 1.0)
    f["logvol_z_long"] = _z(lv, _LONG).to_numpy()
    f["logdvol"] = ldv.to_numpy()
    f["logdvol_z_long"] = _z(ldv, _LONG).to_numpy()
    f["dist_close_30d"] = np.log(c / c.rolling(_MONTH, min_periods=_MONTH).mean()).to_numpy()
    f["gap"] = (px["filled"].to_numpy(bool) if "filled" in px else np.zeros(len(px), bool)).astype(float)
    f["zero_vol"] = (v.to_numpy() <= 0).astype(float)
    return f


def har(pair: str, px: pd.DataFrame) -> pd.DataFrame:
    c, h, l = (px[k].astype(float) for k in ("close", "high", "low"))
    lc = np.log(c)
    r1 = lc.diff()
    out = {"date": px["date"]}
    for n in (1, 4, 16, 64, 256):
        out[f"ret_{n}"] = (lc - lc.shift(n)).to_numpy()
    rv = {}
    for n in (4, 16, 64, 256):
        rv[n] = np.sqrt((r1 ** 2).rolling(n, min_periods=n).sum())
        out[f"lrv_{n}"] = np.log(rv[n] + 1e-8).to_numpy()
    pk = np.log(h / l) ** 2 / (4 * np.log(2))
    for n in (16, 64, 256):
        out[f"lpark_{n}"] = np.log(np.sqrt(pk.rolling(n, min_periods=n).mean()) + 1e-8).to_numpy()
    out["rv16_256"] = np.log((rv[16] + 1e-8) / (rv[256] * np.sqrt(16 / 256) + 1e-8)).to_numpy()
    return pd.DataFrame(out)


if "raw8_plus" not in INPUT_SETS:
    register_input_set("raw8_plus", builder=raw8_plus, note="addendum 1: raw8 + what it drops (long volume, "
                       "liquidity level, 30-day price distance, gap / zero-volume flags)")
    register_input_set("har", builder=har, note="addendum 1: multi-scale returns, realised and Parkinson vol")
