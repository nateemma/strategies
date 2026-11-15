"""Leaked trend signals for oracle screens (feature 055): LOOKAHEAD by design, used only through
utils/LeakOracle.py (which refuses to run outside backtest). Strategy-agnostic: a class selects one with
LEAK_SIGNAL and sets ZL_SPAN / ZL_H.

  zlema_trend: log(z[t+h] / z[t]), z = EMA_n(2*close - close.shift((n-1)//2)), EMA adjust=False
  raw_trend:   log(close[t+h] / close[t])
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils.LeakOracle import register_leaked_signal


def zlema(close: pd.Series, n: int) -> pd.Series:
    c = close.astype(float)
    return (2 * c - c.shift((int(n) - 1) // 2)).ewm(span=int(n), adjust=False).mean()


def zlema_trend(strategy, dataframe):
    z = zlema(dataframe["close"], strategy.ZL_SPAN)
    return np.log(z.shift(-int(strategy.ZL_H)) / z)


def raw_trend(strategy, dataframe):
    c = dataframe["close"].astype(float)
    return np.log(c.shift(-int(strategy.ZL_H)) / c)


register_leaked_signal("zlema_trend", zlema_trend, "ZL_H")
register_leaked_signal("raw_trend", raw_trend, "ZL_H")


class TrendOracleAttrs:
    """Declares the oracle attributes; they never shape model weights."""
    ZL_SPAN = 24
    ZL_H = 16
    MODEL_KEY_IGNORED = ("ZL_SPAN", "ZL_H")
