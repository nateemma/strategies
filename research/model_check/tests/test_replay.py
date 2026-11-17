"""057 T010: replay agreement, and why the replay must use the full pass's load start (research.md R11)."""
import numpy as np
import pandas as pd
from research.model_check.core.instrument import replay_agreement
from research.model_check.core.verdict import instrument_failures


def _frame(n=400):
    d = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"date": d, "pair": "P0", "pred__y": np.random.default_rng(2).normal(size=n)})


def test_identical_replay_passes():
    s = _frame()
    assert replay_agreement(s, s.copy(), "pred__y", 200, 1e-5)["pass"]


def test_replay_above_tolerance_fails_and_names_fold():
    s = _frame()
    r = s.copy()
    r.loc[10, "pred__y"] += 1e-3
    res = replay_agreement(s, r, "pred__y", 200, 1e-5)
    assert not res["pass"]
    assert instrument_failures({"replay_agreement": {"plan/f03": res}, "label_agreement": 1.0}) == \
        ["replay_agreement[plan/f03]"]


def test_too_few_replay_bars_fail():
    s = _frame()
    assert not replay_agreement(s, s.head(100), "pred__y", 200, 1e-5)["pass"]


def test_shorter_load_start_differs_for_a_causal_normaliser():
    """a trailing z-score (window 96) computed from a later load start differs on the overlapping bars: a mid-window
    replay would fail spuriously, so the replay re-predicts the first bars with the full pass's load start."""
    x = pd.Series(np.random.default_rng(4).normal(size=600))

    def z(s):
        m, sd = s.rolling(96, min_periods=20).mean(), s.rolling(96, min_periods=20).std()
        return (s - m) / sd

    full = z(x).iloc[300:330].to_numpy()
    late = z(x.iloc[280:]).iloc[20:50].to_numpy()
    assert np.nanmax(np.abs(full - late)) > 1e-3


def test_replay_counts_every_bar_of_the_window_across_present_pairs():
    """amendment 1: a pair absent from the replay window must not shrink the compared count below the window's bars."""
    d = pd.date_range("2024-01-01", periods=288, freq="15min", tz="UTC")
    s = pd.concat([pd.DataFrame({"date": d, "pair": f"P{k}", "pred__y": 0.1 * k}) for k in range(9)], ignore_index=True)
    res = replay_agreement(s, s.copy(), "pred__y", 200, 1e-5)
    assert res["bars"] == 9 * 288 and res["pass"]
