"""047 R3/R4: the fixed crossing grammar, ZLEMA, and the gap series a - b per pair frame."""
from __future__ import annotations

import numpy as np
import pandas as pd

#: (id, family, a, b, extras). b is a column name, "zlema:<n>" or a float constant.
#: extras (R9): "atr" (gap / (atr_pct * close)), "close" (gap / close), "ema:<s>:<l>", "sma:<s>:<l>"
GRAMMAR: tuple[tuple, ...] = (
    ("ema_x", "a", "EMACross:ema_short", "EMACross:ema_long", ("atr", "ema:6:48")),
    ("sma_x", "a", "SMACross:sma_short", "SMACross:sma_long", ("atr", "sma:6:48")),
    ("tema_x", "a", "TEMACross:tema_short", "TEMACross:tema_long", ("atr",)),
    ("zlema_x", "a", "zlema:6", "zlema:48", ("atr", "ema:6:48")),
    ("close_ema200", "a", "close", "base:ema200", ("atr", "close")),
    ("tenkan_kijun", "a", "Ichimoku:tenkan_sen", "Ichimoku:kijun_sen", ("atr",)),
    ("macd_sig", "b", "base:macdhist", 0.0, ()),
    ("ppo0", "b", "PPO:ppo", 0.0, ()),
    ("apo0", "b", "APO:apo", 0.0, ()),
    ("ao0", "b", "AO:aosc", 0.0, ()),
    ("trix0", "b", "TRIX:trix", 0.0, ()),
    ("kst0", "b", "KST:kst", 0.0, ()),
    ("tsi_sig", "b", "TSI:tsi", "TSI:signal", ()),
    ("wt_x", "b", "WTO:wt1", "WTO:wt2", ()),
    ("vortex_x", "b", "VORTEX:VIp", "VORTEX:VIm", ()),
    ("aroon_x", "b", "Aroon:aroonup", "Aroon:aroondown", ()),
    ("di_x", "b", "base:plus_di_scaled", "base:minus_di_scaled", ()),
    ("rsi30", "c", "base:rsi", 30.0, ()),
    ("rsi70", "c", "base:rsi", 70.0, ()),
    ("cci_m100", "c", "base:cci", -100.0, ()),
    ("cci_p100", "c", "base:cci", 100.0, ()),
    ("mfi20", "c", "MFI:mfi", 20.0, ()),
    ("mfi80", "c", "MFI:mfi", 80.0, ()),
    ("stc25", "c", "STC:stc", 25.0, ()),
    ("stc75", "c", "STC:stc", 75.0, ()),
    ("fss_m09", "c", "base:fisher_ss", -0.9, ()),
    ("fss_0", "c", "base:fisher_ss", 0.0, ()),
    ("fss_p09", "c", "base:fisher_ss", 0.9, ()),
    ("fwr_m09", "c", "base:fisher_wr", -0.9, ()),
    ("fwr_0", "c", "base:fisher_wr", 0.0, ()),
    ("fwr_p09", "c", "base:fisher_wr", 0.9, ()),
    ("z_m2", "c", "ZScore:zscore", -2.0, ()),
    ("z_p2", "c", "ZScore:zscore", 2.0, ()),
    ("guard_m09", "c", "base:guard_metric", -0.9, ()),
    ("guard_p09", "c", "base:guard_metric", 0.9, ()),
    ("bbp_m1", "c", "base:bb_position", -1.0, ()),
    ("bbp_p1", "c", "base:bb_position", 1.0, ()),
    ("psar_flip", "d", "base:sar_trend", 0.5, ()),
    ("close_cloud_top", "d", "close", "Ehlers_Ichimoku:cloud_top", ("atr", "close")),
    ("close_cloud_bot", "d", "close", "Ehlers_Ichimoku:cloud_bottom", ("atr", "close")),
    ("ctl_bbmid", "ctl", "close", "base:bb_middleband", ("atr", "close")),
)
IDS = tuple(g[0] for g in GRAMMAR)
BY_ID = {g[0]: g for g in GRAMMAR}
POSITIVE = "ctl_bbmid"
RANDOM = "ctl_random"
#: alias candidates outside the grammar, reported only (R5)
ALIAS_CANDIDATES = (("ctl_bbmid", ("base:bb_position", 0.0)), ("cci_p100", ("CCI:cci", 100.0)),
                    ("cci_m100", ("CCI:cci", -100.0)), ("close_cloud_top", ("close", "Ichimoku:senkou_span_a")))


def zlema(close: pd.Series, n: int) -> pd.Series:
    lag = (n - 1) // 2
    src = 2 * close - close.shift(lag)
    return src.ewm(span=n, adjust=False, ignore_na=True).mean()


def columns_needed() -> list[str]:
    cols = {"close", "base:atr_pct", "meta:data_ok", "volume", "base:gbb_candidate", "base:macd", "base:macdsignal"}
    for _, _, a, b, _ in GRAMMAR:
        for x in (a, b):
            if isinstance(x, str) and not x.startswith("zlema:"):
                cols.add(x)
    for _, (a, b) in ALIAS_CANDIDATES:
        for x in (a, b):
            if isinstance(x, str):
                cols.add(x)
    return sorted(cols)


def _side(f: pd.DataFrame, x) -> np.ndarray:
    if isinstance(x, float):
        return np.full(len(f), x)
    if x.startswith("zlema:"):
        return zlema(f["close"].astype(float), int(x.split(":")[1])).to_numpy(float)
    return f[x].to_numpy(float)


def gap(f: pd.DataFrame, a, b) -> np.ndarray:
    g = _side(f, a) - _side(f, b)
    g[~np.isfinite(g)] = np.nan
    return g


def series(f: pd.DataFrame, sid: str) -> np.ndarray:
    _, _, a, b, _ = BY_ID[sid]
    return gap(f, a, b)
