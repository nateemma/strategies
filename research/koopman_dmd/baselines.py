"""050 R4 baselines per pair: EW AR(1) of u (same half-life), VR16, RV96, monthly GARCH(1,1) persistence
(refit at each month start on the prior 30 days)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

HALF_LIFE = 960


def ew_ar1(u: np.ndarray) -> np.ndarray:
    s = pd.Series(u)
    xy = (s * s.shift(1)).ewm(halflife=HALF_LIFE, adjust=False, ignore_na=True).mean()
    xx = (s.shift(1) ** 2).ewm(halflife=HALF_LIFE, adjust=False, ignore_na=True).mean()
    return (xy / xx).to_numpy()


def vr16(r: np.ndarray) -> np.ndarray:
    s = pd.Series(r)
    r16 = s.rolling(16).sum()
    v16 = (r16 ** 2).ewm(halflife=HALF_LIFE, adjust=False, ignore_na=True).mean()
    v1 = (s ** 2).ewm(halflife=HALF_LIFE, adjust=False, ignore_na=True).mean()
    return (v16 / (16 * v1)).to_numpy()


def rv96(r: np.ndarray) -> np.ndarray:
    return pd.Series(r).rolling(96, min_periods=48).std().to_numpy()


def garch_persistence(dates: pd.Series, r: np.ndarray) -> np.ndarray:
    from arch import arch_model

    d = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    out = np.full(len(r), np.nan)
    months = pd.date_range(d.min().normalize().replace(day=1), d.max(), freq="MS", tz="UTC")
    for m in months:
        tr = (d >= m - pd.Timedelta(days=30)) & (d < m)
        x = r[tr]
        x = x[np.isfinite(x)]
        if len(x) < 1000:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = arch_model(100 * x, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
            pers = float(res.params["alpha[1]"] + res.params["beta[1]"])
        except Exception:
            continue
        nxt = m + pd.offsets.MonthBegin(1)
        out[(d >= m) & (d < nxt)] = pers
    return out
