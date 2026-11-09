"""043 causal feature set for the achievable-skill predictors (research R7, FR-010).

The strategy's own indicators (Ichimoku lines at Ichimoku's buy_params periods, RSI, ADX, ATR%,
Bollinger width, volume, 1 h trend), lagged log returns, and 037's strongest single column
(atr_pct_roll). Every column passes tests/test_features.py's truncation test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import talib.abstract as ta
from finta import TA as fta

from research.leak_oracle import common as C

TENKAN, KIJUN, SENKOU, CHIKOU = 12, 26, 52, 26  # SimpleStrategies/Ichimoku.py buy_params
LAGS = (1, 4, 16, 26, 64, 96)


def load(pair: str, tf: str) -> pd.DataFrame:
    d = pd.read_feather(C.DATADIR / f"{pair.replace('/', '_')}-{tf}.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.sort_values("date").reset_index(drop=True)


def build(pair: str, df15: pd.DataFrame | None = None, df1h: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features indexed by 15m candle open date. Row t uses only candles that closed by t + 15 min."""
    d = (load(pair, "15m") if df15 is None else df15).copy().reset_index(drop=True)
    h = (load(pair, "1h") if df1h is None else df1h).copy().reset_index(drop=True)
    lc = np.log(d["close"].astype(float))
    f = pd.DataFrame({"date": d["date"]})
    for n in LAGS:
        f[f"ret_{n}"] = lc - lc.shift(n)
    f["rsi14"] = ta.RSI(d, timeperiod=14)
    f["adx14"] = ta.ADX(d, timeperiod=14)
    atr_pct = ta.ATR(d, timeperiod=14) / d["close"]
    f["atr_pct"] = atr_pct
    f["atr_pct_roll"] = atr_pct.rolling(20).mean()
    mid = d["close"].rolling(20).mean()
    sd = d["close"].rolling(20).std(ddof=0)
    f["bb_width"] = 4 * sd / mid
    ich = fta.ICHIMOKU(d, tenkan_period=TENKAN, kijun_period=KIJUN, senkou_period=SENKOU,
                       chikou_period=CHIKOU)
    close = d["close"].astype(float)
    f["tenkan_rel"] = ich["TENKAN"] / close - 1
    f["kijun_rel"] = ich["KIJUN"] / close - 1
    f["span_a_rel"] = ich["senkou_span_a"] / close - 1
    f["span_b_rel"] = ich["SENKOU"] / close - 1
    f["cloud_thick"] = (ich["senkou_span_a"] - ich["SENKOU"]).abs() / close
    lv = np.log1p(d["volume"].astype(float))
    f["vol_rel"] = lv - lv.rolling(96).mean()
    # 1 h trend: a 1 h candle opening at D is usable from D + 1 h, i.e. for the 15m row whose
    # close (date + 15 min) is >= D + 1 h.
    h["ema200"] = ta.EMA(h, timeperiod=200)
    h["h_trend"] = h["close"] / h["ema200"] - 1
    h["avail"] = h["date"] + pd.Timedelta(hours=1)
    key = pd.DataFrame({"k": d["date"] + pd.Timedelta(minutes=15)})
    m = pd.merge_asof(key, h[["avail", "h_trend"]].dropna(), left_on="k", right_on="avail",
                      direction="backward")
    f["h_trend"] = m["h_trend"].to_numpy()
    return f.set_index("date")


COLUMNS = (tuple(f"ret_{n}" for n in LAGS) + ("rsi14", "adx14", "atr_pct", "atr_pct_roll", "bb_width",
           "tenkan_rel", "kijun_rel", "span_a_rel", "span_b_rel", "cloud_thick", "vol_rel", "h_trend"))
