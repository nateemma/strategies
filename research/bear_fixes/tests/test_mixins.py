"""052 mixins on fakes: the lock composes with the parent stop; the cap counts underwater trades."""
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "NNNC"))
from _bear_exits import ProfitLockMixin  # noqa: E402

T0 = datetime(2022, 1, 1, tzinfo=timezone.utc)


class _Parent:
    PARENT = 1.0

    def custom_stoploss(self, *a, **k):
        return self.PARENT


class _S(ProfitLockMixin, _Parent):
    timeframe = "15m"

    def __init__(self, highs, trigger=0.01, parent=1.0):
        self.PROFIT_LOCK_TRIGGER, self.PARENT = trigger, parent
        df = pd.DataFrame({"date": pd.date_range(T0, periods=len(highs), freq="15min", tz="UTC"), "high": highs})
        self.dp = SimpleNamespace(get_analyzed_dataframe=lambda p, tf: (df, None))


TRADE = SimpleNamespace(open_rate=100.0, open_date_utc=T0)


def _call(s, rate=102.0, after_fill=False):
    return s.custom_stoploss("X/USDT", TRADE, T0, rate, 0.0, after_fill)


def test_neutral_returns_parent():
    assert _call(_S([105.0], trigger=None, parent=-0.04)) == -0.04


def test_no_lock_below_trigger():
    assert _call(_S([100.5, 100.9])) == 1.0


def test_lock_inside_grace_sets_breakeven():
    r = _call(_S([100.5, 101.2]), rate=102.0)
    assert abs(102.0 * (1 + r) - 100.25) < 1e-9


def test_lock_takes_tighter_of_parent():
    assert _call(_S([101.2], parent=-0.001), rate=102.0) == -0.001        # parent tighter
    r = _call(_S([101.2], parent=-0.05), rate=102.0)
    assert abs(102.0 * (1 + r) - 100.25) < 1e-9                           # lock tighter


def test_lock_at_market_when_below_level():
    assert _call(_S([101.2]), rate=100.0) < 0 and _call(_S([101.2]), rate=100.0) > -1e-5


def test_after_fill_untouched():
    assert _call(_S([101.2], parent=-0.27), after_fill=True) == -0.27
