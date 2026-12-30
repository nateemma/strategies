# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_Kraken: the best Kraken book of our studies as one strategy to train, backtest and run dry or live (specs/124-kraken-book-live).

It buys deep dips on ten coins (the NNNC width book); a small neural network, volatility and Bitcoin's 200-day average set the stake.
Buys and planned sells are first offered as resting (maker) orders. How to download data, train, backtest and run it: NNNC/README.md.

RESULTS ARE PROVISIONAL. Every setting was chosen on past years that had already been studied. Do not trade money you cannot lose.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = next(p for p in (HERE, *HERE.parents) if (p / "Framework").is_dir())
for _p in (STRAT, STRAT / "NNNC", STRAT / "LongShort"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from _calibration import CalibrationMixin  # noqa: E402
from _long_book import LongBookMixin  # noqa: E402
from _mk_exec import MakerMixin  # noqa: E402
from _mk_exit import MakerExitMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_Kraken(LongBookMixin, CalibrationMixin, MakerExitMixin, MakerMixin, NNNC_CS_ARO_KN_G03):
    BEAR_PAIR = "BTC/USD"
    MK_ENTRY = True                       # a buy is first offered as a resting order; unfilled after one bar it buys at the market
    MK_FALLBACK = True
    MX_ON = True                          # the same for planned sells; stops always sell at the market

    def _mk_log(self, rec: dict) -> None:
        """no research log files"""

    _mx_log = _mk_log
