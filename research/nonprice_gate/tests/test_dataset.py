"""051 dataset alignment rules on synthetic data (no downloads)."""
import numpy as np
import pandas as pd

from research.nonprice_gate import dataset as D

T0 = pd.Timestamp("2022-01-01", tz="UTC")


def _dates(n=96 * 5):
    return pd.date_range(T0, periods=n, freq="15min")


def test_daily_value_usable_from_next_midnight():
    s = pd.Series([1.0, 2.0], index=[T0, T0 + pd.Timedelta(days=1)])
    out = D._daily(s, _dates())
    # bar opening 23:45 on day 0 closes at 00:00 day 1: value of day 0 becomes usable exactly then
    assert np.isnan(out[T0 + pd.Timedelta(hours=23, minutes=30)])
    assert out[T0 + pd.Timedelta(hours=23, minutes=45)] == 1.0
    assert out[T0 + pd.Timedelta(days=1, hours=23, minutes=45)] == 2.0


def test_funding_asof_uses_settlement_by_bar_close():
    t = pd.Series([T0 + pd.Timedelta(hours=8)])
    out = D._asof(t, pd.Series([0.001]), _dates())
    assert np.isnan(out[T0 + pd.Timedelta(hours=7, minutes=30)])
    assert out[T0 + pd.Timedelta(hours=7, minutes=45)] == 0.001


def test_median_needs_six_alts():
    d = _dates(4)
    cols = {i: pd.Series(float(i), index=d) for i in range(5)}
    assert D._median(cols).isna().all()
    cols[5] = pd.Series(5.0, index=d)
    assert (D._median(cols) == 2.5).all()


def test_truncate_daily_drops_unpublished():
    raw = {"premium": {}, "spot": {}, "metrics": {}, "funding": {},
           **{k: pd.Series([1.0, 2.0], index=[T0, T0 + pd.Timedelta(days=1)])
              for k in ("fng", "stable", "spx", "vix", "dxy")}}
    cut = T0 + pd.Timedelta(hours=23, minutes=45)
    t = D.truncate(raw, cut)
    assert list(t["fng"].values) == [1.0]
