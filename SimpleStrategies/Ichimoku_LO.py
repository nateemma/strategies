"""Ichimoku with a LEAK ORACLE on its Chikou confirmation (feature 043). Research instrument only.

finta's CHIKOU span is close.shift(-chikou_period): on row t it holds the close 26 candles in the
FUTURE, so "Chikou above price" means close[t+26] > close[t]. This file registers that value as a
leaked signal and defines the oracle-off class. Off (the default) is byte-identical to Ichimoku.
Perfect, degraded and replay arms subclass this and set only LEAK_ORACLE (see
research/leak_oracle/generate.py); every non-off arm refuses to run outside backtest.
"""
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from Ichimoku import Ichimoku  # noqa: E402
from utils.LeakOracle import LeakOracleMixin, register_leaked_signal  # noqa: E402


def chikou_future_return(strategy, dataframe):
    """The leaked Chikou value as a return: close N candles ahead over close now (NaN at the end)."""
    n = int(strategy.entry_chikou_period.value)
    return dataframe["close"].shift(-n) / dataframe["close"] - 1


register_leaked_signal("ichimoku_chikou", chikou_future_return, "entry_chikou_period")


class Ichimoku_LO(LeakOracleMixin, Ichimoku):
    LEAK_SIGNAL = "ichimoku_chikou"
    LEAK_ORACLE = {"mode": "off"}
