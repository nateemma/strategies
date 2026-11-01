# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
"""Vol-expansion move / no-move labels (research/vx_heads/preregistration.json).

ratio_H(t) = max over bars t+1..t+H of max(high/close_t - 1, 1 - low/close_t), divided by atr_pct(t)
(Wilder ATR(14) of the raw candles / close, as NNMTStrategy.get_profit_target). vx_H = ratio_H >= k_H.
The last H bars have no label (NaN). Lookahead is the point: these are training targets only.
"""

import numpy as np
import pandas as pd


def atr_pct(high, low, close) -> np.ndarray:
    high, low, close = (np.asarray(x, dtype=float) for x in (high, low, close))
    prev = np.roll(close, 1)
    prev[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    atr = pd.Series(tr).ewm(alpha=1.0 / 14, adjust=False).mean().to_numpy()
    return atr / np.maximum(close, 1e-12)


def future_ratio(high, low, close, horizon: int) -> np.ndarray:
    """ratio_H per bar; NaN where fewer than H future bars exist."""
    high, low, close = (pd.Series(np.asarray(x, dtype=float)) for x in (high, low, close))
    fh = high.shift(-1)[::-1].rolling(horizon, min_periods=horizon).max()[::-1]
    fl = low.shift(-1)[::-1].rolling(horizon, min_periods=horizon).min()[::-1]
    exc = np.maximum(fh / close - 1.0, 1.0 - fl / close).to_numpy()
    return exc / atr_pct(high, low, close)


def past_ratio(high, low, close, horizon: int) -> np.ndarray:
    """The trailing analogue: excursion over bars t-H+1..t from close_{t-H}, relative to atr_pct(t-H)."""
    high, low, close = (pd.Series(np.asarray(x, dtype=float)) for x in (high, low, close))
    ph = high.rolling(horizon, min_periods=horizon).max()
    pl = low.rolling(horizon, min_periods=horizon).min()
    c0 = close.shift(horizon)
    a0 = pd.Series(atr_pct(high, low, close)).shift(horizon)
    return (np.maximum(ph / c0 - 1.0, 1.0 - pl / c0) / a0).to_numpy()


def vx_label(high, low, close, horizon: int, k: float) -> np.ndarray:
    r = future_ratio(high, low, close, horizon)
    return np.where(np.isfinite(r), (r >= k).astype(float), np.nan)
