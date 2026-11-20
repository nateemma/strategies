"""058 audit follow-up: a sell label's adverse excursion is the largest RISE over the NEXT `horizon` bars.

Before the fix every sell-side MAE was `_max_adverse_excursion(close[::-1], h)[::-1]`, which reverses the window: it
measured how far close[t] stood above the PREVIOUS h closes, so a sell label (and every buy label's "sell would also
be optimal" conflict check) depended on the past run-up, not on the trade's own path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Framework import TrainingSignals as T

H = 48


def _df(close):
    close = np.asarray(close, float)
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0})


def test_short_mae_is_the_largest_forward_rise():
    c = np.array([100.0, 101.0, 99.0, 103.0, 98.0])
    got = T._max_adverse_excursion_short(c, 2)
    assert got[0] == pytest.approx(0.01)          # next 2: 101, 99 -> +1%
    assert got[1] == pytest.approx(2 / 101)       # 99, 103 -> +2/101
    assert got[3] == pytest.approx(-5 / 103)      # only 98 left: never rises
    assert np.isnan(got[4])


def test_a_past_run_up_does_not_block_a_clean_short():
    # +10% run-up, a local top, then a clean 3% fall with no adverse rise
    path = np.r_[np.linspace(90.0, 99.0, 30), 100.0, np.linspace(99.5, 97.0, 10), np.full(60, 97.0)]
    t = 30
    s = T.labels_local_min_followthrough_sell(_df(path), horizon=H, min_loss=0.02, max_drawdown=0.04).to_numpy()
    assert s[t] == 1
    f = T.get_train_sell_signals(_df(path), method=T.LabelMethod.forward_mae,
                                 params={"horizon": H, "min_loss": 0.02, "max_drawdown": 0.02}).to_numpy()
    assert f[t] == 1


def test_a_forward_spike_against_the_short_blocks_it():
    path = np.r_[np.full(30, 100.0), 100.0, 105.0, np.linspace(99.0, 95.0, 10), np.full(60, 95.0)]
    s = T.labels_local_min_followthrough_sell(_df(path), horizon=H, min_loss=0.02, max_drawdown=0.04).to_numpy()
    assert s[30] == 0


SELL_SIDE = {
    "local_min_followthrough_sell": (lambda d: T.labels_local_min_followthrough_sell(
        d, horizon=H, min_loss=0.02, max_drawdown=0.04), 3),
    "local_min_followthrough (sell conflict check)": (lambda d: T.labels_local_min_followthrough(
        d, horizon=H, min_gain=0.02, max_drawdown=0.04), 3),
    "forward_return_mae_cap (sell conflict check)": (lambda d: T.labels_forward_return_mae_cap(
        d, horizon=H, min_gain=0.02, max_drawdown=0.02), 0),
    "forward_mae sell accessor": (lambda d: T.get_train_sell_signals(
        d, method=T.LabelMethod.forward_mae, params={"horizon": H, "min_loss": 0.02, "max_drawdown": 0.02}), 0),
}


@pytest.mark.parametrize("name", list(SELL_SIDE))
def test_label_reads_no_bar_before_its_own_window(name):
    """perturb bar k: the label may change only at bars t with k in [t - window_k, t + H]"""
    fn, window_k = SELL_SIDE[name]
    rng = np.random.default_rng(7)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, 4000)))
    y0 = fn(_df(c)).to_numpy()
    for k in range(500, 3600, 250):
        p = c.copy()
        p[k] *= 0.90            # a dip at k: under the old reversed window every later bar "rose" >= 10% from it
        y1 = fn(_df(p)).to_numpy()
        ch = np.flatnonzero(y0 != y1)
        assert (ch <= k + window_k).all(), f"{name}: bar {k} changed labels at {ch[ch > k + window_k][:5]}"
