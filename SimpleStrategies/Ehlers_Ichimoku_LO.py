"""Ehlers_Ichimoku with a LEAK ORACLE on its Chikou value (feature 043, Story 5: reuse on a second
strategy). Only this file is needed: the instrument (utils/LeakOracle.py), the harness and
Framework/ are untouched. The horizon is Ehlers_Ichimoku's own entry_chikou_period (10 in its
buy_params). Non-off arms refuse to run outside backtest.
"""
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from Ehlers_Ichimoku import Ehlers_Ichimoku  # noqa: E402
from utils.LeakOracle import LeakOracleMixin, register_leaked_signal  # noqa: E402


def ehlers_chikou_future_return(strategy, dataframe):
    n = int(strategy.entry_chikou_period.value)
    return dataframe["close"].shift(-n) / dataframe["close"] - 1


register_leaked_signal("ehlers_ichimoku_chikou", ehlers_chikou_future_return, "entry_chikou_period")


class Ehlers_Ichimoku_LO(LeakOracleMixin, Ehlers_Ichimoku):
    LEAK_SIGNAL = "ehlers_ichimoku_chikou"
    LEAK_ORACLE = {"mode": "off"}


class Ehlers_Ichimoku_LO_perfect(Ehlers_Ichimoku_LO):
    LEAK_ORACLE = {"mode": "perfect"}
