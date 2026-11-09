import numpy as np
import pandas as pd

from research.leak_oracle.predictors import day_block_permute


def test_day_block_permute_moves_whole_days_and_keeps_the_multiset():
    dates = pd.date_range("2024-01-01", periods=96 * 5, freq="15min", tz="UTC")[::7].to_numpy()
    y = (pd.DatetimeIndex(dates).day.to_numpy() % 2).astype(int)  # constant within each day
    out = day_block_permute(y, dates, np.random.default_rng(1))
    assert sorted(out) == sorted(y)
    runs = np.split(out, np.flatnonzero(np.diff(out)) + 1)
    sizes = pd.Series(pd.DatetimeIndex(dates).floor("D")).value_counts()
    assert all(any(len(r) >= s for s in sizes) for r in runs)  # day blocks stay contiguous
    assert not np.array_equal(out, y) or len(sizes) == 1
