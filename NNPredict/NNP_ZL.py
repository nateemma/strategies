# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Trend oracle on the NNPredict default book (feature 055, research/zlema_oracle/): NNPredict_LSTM_RawInd
with a LOOKAHEAD ZLEMA / raw trend confirmation ANDed on its entries (utils/TrendOracleSignals.py,
utils/LeakOracle.py). Off (the default) is NNPredict_LSTM_RawInd exactly. Never promotable."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from utils.LeakOracle import LeakOracleMixin  # noqa: E402
from utils.TrendOracleSignals import TrendOracleAttrs  # noqa: E402
from NNPredict_LSTM_RawInd import NNPredict_LSTM_RawInd  # noqa: E402


class NNP_ZL(LeakOracleMixin, TrendOracleAttrs, NNPredict_LSTM_RawInd):
    LEAK_SIGNAL = "zlema_trend"
