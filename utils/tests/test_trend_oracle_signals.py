import numpy as np
import pandas as pd

from utils.TrendOracleSignals import raw_trend, zlema, zlema_trend


class S:
    ZL_SPAN, ZL_H = 24, 16


def test_zlema_is_causal():
    rng = np.random.default_rng(1)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500))))
    assert np.allclose(zlema(c.iloc[:400], 24).to_numpy(), zlema(c, 24).iloc[:400].to_numpy(), equal_nan=True)


def test_zlema_has_no_lag_on_a_line():
    c = pd.Series(np.arange(1000, dtype=float) + 100)
    z, e = zlema(c, 24), c.ewm(span=24, adjust=False).mean()
    assert abs((c - e).iloc[-1] - 11.5) < 1e-6          # EMA lags (n-1)/2 bars on a unit-slope line
    assert abs((c - z).iloc[-1] - 0.5) < 1e-6           # ZLEMA: only the integer rounding of L remains


def test_targets_look_h_ahead_and_end_nan():
    c = pd.Series(np.linspace(100, 200, 300))
    df = pd.DataFrame({"close": c})
    r = raw_trend(S, df)
    assert np.isclose(r.iloc[10], np.log(c.iloc[26] / c.iloc[10]))
    assert r.iloc[-16:].isna().all() and zlema_trend(S, df).iloc[-16:].isna().all()
