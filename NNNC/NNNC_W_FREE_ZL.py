# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Trend oracle on the gbb width book (feature 055, research/zlema_oracle/): NNNC_W_FREE with a LOOKAHEAD
ZLEMA / raw trend confirmation ANDed on its entries (utils/TrendOracleSignals.py, utils/LeakOracle.py).
Off (the default) is NNNC_W_FREE exactly. Never promotable."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from utils.LeakOracle import LeakOracleMixin  # noqa: E402
from utils.TrendOracleSignals import TrendOracleAttrs  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_W_FREE_ZL(LeakOracleMixin, TrendOracleAttrs, NNNC_W_FREE):
    LEAK_SIGNAL = "zlema_trend"
