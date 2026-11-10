"""046 T003: the burst sizer's stake algebra, tag composition and placebo."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "NNNC"))

import _burst_sizer as B  # noqa: E402
from _width_sizer import WidthSizerMixin  # noqa: E402

KEY = "20210101-20230101"


class _Book:
    """Stands in for WidthBookMixin + BaseStrategy: a mask, tags, and a stake pass-through."""
    MODEL_TRAIN_TIMERANGE = KEY
    curr_pair = "BTC/USDT"

    def __init__(self, mask):
        self._mask = np.asarray(mask, bool)

    def get_entry_conditions(self, dataframe):
        self._st_tags = np.array(["gbb:model" if m else "" for m in self._mask], dtype=object)
        return pd.Series(self._mask, index=dataframe.index)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        return proposed_stake


class Burst(B.BurstSizerMixin, _Book):
    BURST_SHARES = {KEY: 0.25}


class _Agree:   # WidthSizerMixin's stake_weight without its freqtrade parameter machinery
    def stake_weight(self, entry_tag):
        return WidthSizerMixin.stake_weight(self, entry_tag)


class BurstOnSizer(B.BurstSizerMixin, _Agree, _Book):
    BURST_SHARES = {KEY: 0.25}
    AGREE_SHARE, STAKE_WEIGHTS = 0.5, (1.0, 0.5)


def _df(periods):
    return pd.DataFrame({"dymi_period": periods,
                         "date": pd.date_range("2023-01-01", periods=len(periods), freq="15min", tz="UTC")})


@pytest.mark.parametrize("s", [0.1, 0.25, 0.5, 0.9])
def test_weights_ratio_and_neutrality(s):
    hi, lo = B.burst_weights(s)
    assert hi / lo == pytest.approx(2.0)
    assert s * hi + (1 - s) * lo == pytest.approx(1.0)
    assert B.burst_weights(s, (1, 1)) == (1.0, 1.0)


def test_tags_only_inside_mask_and_nan_is_calm():
    st = Burst([True, True, False, True])
    mask = st.get_entry_conditions(_df([7.0, 14.0, 5.0, np.nan]))
    assert list(mask) == [True, True, False, True]
    assert list(st._st_tags) == ["gbb:model:burst", "gbb:model:calm", "", "gbb:model:calm"]


def test_stake_alone():
    st = Burst([True])
    hi, lo = B.burst_weights(0.25)
    assert st.custom_stake_amount("X", None, 1, 100.0, 1, 1e9, 1, "gbb:model:burst", "long") == pytest.approx(100 * hi)
    assert st.custom_stake_amount("X", None, 1, 100.0, 1, 1e9, 1, "gbb:model:calm", "long") == pytest.approx(100 * lo)
    assert st.custom_stake_amount("X", None, 1, 1e9, 1, 50.0, 1, "gbb:model:burst", "long") == 50.0


def test_composes_with_agree_weight():
    st = BurstOnSizer([True])
    hi, lo = B.burst_weights(0.25)
    wa = WidthSizerMixin.stake_weight(st, "gbb:model:agree")
    wd = WidthSizerMixin.stake_weight(st, "gbb:model:disagree")
    assert wa == pytest.approx(4 / 3) and wd == pytest.approx(2 / 3)
    assert st.stake_weight("gbb:model:agree:burst") == pytest.approx(hi * wa)
    assert st.stake_weight("gbb:model:disagree:calm") == pytest.approx(lo * wd)


def test_not_applied_twice_under_width_sizer():
    class Stack(B.BurstSizerMixin, WidthSizerMixin, _Book):   # the real WidthSizerMixin.custom_stake_amount
        BURST_SHARES = {KEY: 0.25}
        AGREE_SHARE, STAKE_WEIGHTS = 0.5, (1.0, 0.5)

    st = Stack.__new__(Stack)
    hi, lo = B.burst_weights(0.25)
    assert st.custom_stake_amount("X", None, 1, 100.0, 1, 1e9, 1, "g:agree:burst", "long") == pytest.approx(100 * hi * 4 / 3)
    assert st.custom_stake_amount("X", None, 1, 100.0, 1, 1e9, 1, "g:disagree:calm", "long") == pytest.approx(100 * lo * 2 / 3)


def test_missing_share_key_raises():
    st = Burst([True])
    st.MODEL_TRAIN_TIMERANGE = "nope"
    with pytest.raises(KeyError):
        st.stake_weight("x:burst")


def test_placebo_deterministic_and_share():
    ts = np.arange(100_000, dtype=np.int64) * 900
    u1, u2 = B.placebo_u("ETH/USDT", ts, 46), B.placebo_u("ETH/USDT", ts, 46)
    assert np.array_equal(u1, u2)
    assert 0 <= u1.min() and u1.max() < 1
    assert abs((u1 < 0.25).mean() - 0.25) < 0.01
    assert not np.array_equal(u1, B.placebo_u("BTC/USDT", ts, 46))

    class P(Burst):
        BURST_SOURCE = "placebo"
    st = P([True] * 400)
    st.get_entry_conditions(_df([14.0] * 400))
    share = np.mean([t.endswith(":burst") for t in st._st_tags])
    assert 0.15 < share < 0.35


def test_strip():
    assert B.strip_burst("a:agree:burst") == "a:agree"
    assert B.strip_burst("a:calm") == "a"
    assert B.strip_burst(None) == ""
