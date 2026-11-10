"""048 R3: an independent dymi_period (from the raw 15m close), the burst flag at each trade's signal bar."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.burst_forward import common as C

FROM = "2026-06-01"


def dymi_period(close: pd.Series) -> pd.Series:
    sd = close.rolling(5).std()
    asd = sd.rolling(10).mean().replace(0, 1.0)
    v = (sd / asd).round().replace(0, 1.0)
    return (14.0 / v).fillna(14.0).clip(5, 30).astype(int)


def pair_series(pair: str, start: str = FROM) -> pd.DataFrame:
    d = pd.read_feather(C.DATA / f"{pair.split('/')[0]}_USDT-15m.feather", columns=["date", "close"])
    d["date"] = pd.to_datetime(d["date"], utc=True)
    d = d[d["date"] >= pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=2)].reset_index(drop=True)
    d["dymi_period"] = dymi_period(d["close"])
    return d


def burst_flags(trades: pd.DataFrame) -> np.ndarray:
    """dymi_period < 14 on the signal bar (open - 15 min); False where the bar is absent."""
    out = np.zeros(len(trades), bool)
    t = pd.to_datetime(trades["open_date"], utc=True) - pd.Timedelta(minutes=C.BAR_MIN)
    for pair, idx in trades.groupby("pair").indices.items():
        s = pair_series(pair).set_index("date")["dymi_period"]
        v = s.reindex(pd.DatetimeIndex(t.iloc[idx]))
        out[idx] = (v < 14).fillna(False).to_numpy()
    return out
