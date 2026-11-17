"""057 model check: registered causal market states (FR-010, research.md R6). Generic maths on OHLC only.

  bbw_hi     bb_width = 4 x std(close, 20, ddof 1) / mean(close, 20) above its trailing 2,880-bar median (per pair)
  volreg_on  cross-pair median of std(log return, 96) / its trailing 2,880-bar median (>= 6 pairs), on unless
             < cut (NaN = on). Same maths as utils/RegimeState.volreg; frames start at `data_start` as 056q did.

Adding a state = one entry in STATES. Each returns, per pair, a boolean-or-NaN Series aligned to the pair's dates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _bb_width(close: pd.Series) -> pd.Series:
    return 4 * close.rolling(20).std() / close.rolling(20).mean()


def bbw_hi(frames: dict[str, pd.DataFrame], cfg: dict) -> dict[str, pd.Series]:
    win = int(cfg.get("trail_bars", 2880))
    out = {}
    for p, f in frames.items():
        bw = _bb_width(f["close"].astype(float))
        med = bw.rolling(win, min_periods=win).median()
        out[p] = (bw > med).where(med.notna() & bw.notna()).astype("boolean")
    return out


def volreg(frames: dict[str, pd.DataFrame], cfg: dict) -> pd.Series:
    start = pd.Timestamp(cfg.get("data_start", "2022-01-01"), tz="UTC")
    win, trail, min_pairs = int(cfg.get("vol_bars", 96)), int(cfg.get("trail_bars", 2880)), int(cfg.get("min_pairs", 6))
    cols = {}
    for p, f in frames.items():
        f = f[pd.to_datetime(f["date"], utc=True) >= start]
        c = pd.Series(f["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(f["date"], utc=True)))
        c = c[~c.index.duplicated(keep="last")].sort_index()
        cols[p] = np.log(c).diff().rolling(win, min_periods=win).std()
    wide = pd.DataFrame(cols).sort_index()
    n = wide.notna().sum(axis=1)
    m = wide.median(axis=1, skipna=True).where(n >= min_pairs)
    return m / m.rolling(trail, min_periods=trail).median()


def volreg_on(frames: dict[str, pd.DataFrame], cfg: dict) -> dict[str, pd.Series]:
    vr = volreg(frames, cfg)
    cut = float(cfg["cut"])
    out = {}
    for p, f in frames.items():
        d = pd.DatetimeIndex(pd.to_datetime(f["date"], utc=True))
        v = vr.reindex(d, method="ffill").to_numpy()
        out[p] = pd.Series(~(v < cut), index=f.index).astype("boolean")    # NaN compares False -> on (056q)
    return out


STATES = {"bbw_hi": bbw_hi, "volreg_on": volreg_on}


def compute(frames: dict[str, pd.DataFrame], cfg: dict[str, dict]) -> dict[str, dict[str, pd.Series]]:
    """{state: {pair: Series}} for the states configured in the pre-registration (cfg = {state: params})."""
    return {name: STATES[name](frames, params) for name, params in cfg.items()}
