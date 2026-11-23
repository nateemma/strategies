"""MakerEntryMixin: off = the parent's price; k bp below the signal-bar close for new long entries only."""

import pandas as pd
import pytest

from utils.MakerEntryMixin import MakerEntryMixin


class _DP:
    def get_analyzed_dataframe(self, pair, timeframe):
        return pd.DataFrame({"close": [99.0, 100.0]}), None


class _Parent:
    timeframe = "15m"
    dp = _DP()

    def custom_entry_price(self, pair, trade, current_time, proposed_rate, entry_tag, side, **kwargs):
        return proposed_rate


def _strat(k):
    return type("S", (MakerEntryMixin, _Parent), {"MAKER_ENTRY_BP": k})()


def _price(s, trade=None, side="long"):
    return s.custom_entry_price(pair="X/USDT", trade=trade, current_time=None, proposed_rate=101.0, entry_tag="t", side=side)


def test_default_off_is_the_parent_price():
    assert MakerEntryMixin.MAKER_ENTRY_BP is None
    assert _price(_strat(None)) == 101.0


@pytest.mark.parametrize("k, want", [(0, 100.0), (5, 99.95), (10, 99.9)])
def test_offset_below_signal_close(k, want):
    assert _price(_strat(k)) == pytest.approx(want)


def test_adds_and_shorts_keep_the_parent_price():
    assert _price(_strat(10), trade=object()) == 101.0
    assert _price(_strat(10), side="short") == 101.0


def test_model_key_ignores_the_switch():
    assert "MAKER_ENTRY_BP" in MakerEntryMixin.MODEL_KEY_IGNORED
    assert "custom_entry_price" in MakerEntryMixin.MODEL_KEY_METHODS_IGNORED
