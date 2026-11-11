"""054 amendment 2: the trailing share at T uses only entries opened strictly before T, within 90 days."""
import numpy as np
import pandas as pd

from research.depth_sizer.shares_t90 import FALLBACK, MIN, series


def test_causal_window_and_fallback():
    od = pd.date_range("2024-01-01", periods=40, freq="1D", tz="UTC")
    t = pd.DataFrame({"open_date": od})
    d = np.arange(40) % 2 == 0
    b = np.zeros(40, bool)
    grid = pd.DatetimeIndex([od[5], od[20], od[20] + pd.Timedelta(minutes=1), od[39] + pd.Timedelta(days=200)])
    s = series(t, d, b, grid)
    assert s.s_d.iloc[0] == FALLBACK[0]                       # 5 earlier trades < MIN
    assert s.n.iloc[1] == 20 and s.s_d.iloc[1] == 0.5          # trade AT T excluded
    assert s.n.iloc[2] == 21
    assert s.n.iloc[3] == 0 and s.s_d.iloc[3] == FALLBACK[0]   # window expired
    assert MIN == 10
