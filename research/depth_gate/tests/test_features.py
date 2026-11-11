"""053 features: alignment tolerance and causality (truncating raw data after T leaves every row <= T unchanged)."""
import numpy as np
import pandas as pd

from research.depth_gate import features as F


def _snap(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=n, freq="7min", tz="UTC") + pd.to_timedelta(rng.integers(0, 60, n), "s")
    return pd.DataFrame({"timestamp": ts, "bid": rng.uniform(1, 2, n), "ask": rng.uniform(1, 2, n)})


def test_tolerance_and_no_future():
    s = _snap()
    grid = pd.date_range("2024-01-01", periods=900, freq="15min", tz="UTC")
    b = F.to_bars(s, grid)
    for T in grid[::37]:
        row = b.loc[T]
        cand = s[(s.timestamp <= T) & (s.timestamp >= T - F.TOL)]
        if len(cand):
            assert row["bid"] == cand.iloc[-1]["bid"]
        else:
            assert np.isnan(row["bid"])


def test_truncation():
    s = _snap(4000)
    grid = pd.date_range("2024-01-01", periods=1800, freq="15min", tz="UTC")
    full = F.pair_features(F.to_bars(s, grid))
    for cut in grid[[400, 900, 1500]]:
        part = F.pair_features(F.to_bars(s[s.timestamp <= cut], grid))
        pd.testing.assert_frame_equal(full.loc[:cut], part.loc[:cut])
