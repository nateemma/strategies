"""047 T004: ZLEMA recurrence and truncation causality."""
import numpy as np
import pandas as pd

from research.crossing_voi.grammar import zlema


def test_recurrence():
    c = pd.Series([1.0, 2.0, 3.0, 2.0, 4.0, 5.0])
    n, lag, a = 3, 1, 2 / 4
    src = 2 * c - c.shift(lag)
    exp = [np.nan, src[1]]
    for v in src[2:]:
        exp.append(a * v + (1 - a) * exp[-1])
    assert np.allclose(zlema(c, n).to_numpy()[1:], exp[1:])


def test_truncation_exact():
    c = pd.Series(np.cumsum(np.random.default_rng(1).normal(size=2000)) + 100)
    full = zlema(c, 48).to_numpy()
    for j in np.random.default_rng(2).integers(60, 2000, 50):
        assert abs(zlema(c.iloc[:j + 1], 48).to_numpy()[-1] - full[j]) <= 1e-9 * abs(full[j])
