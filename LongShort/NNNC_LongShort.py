# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_LongShort: one strategy that buys some coins and shorts others, on Binance global futures (specs/122-long-short-class).

  long side   the NNNC width book: buys deep dips on `longshort.long_pairs`, with a small neural network setting the stake
  short side  a fixed rule without a model on `longshort.short_pairs`: joins falls near the 7-day low (_short_side.py)

How to download data, train, backtest and run it: LongShort/README.md.

RESULTS ARE PROVISIONAL. Every setting was chosen on past years that had already been studied; tests on new data are read from 2027 on.
The short side's weak points: its gain in 2025-26 rests on a few days of sharp falls, it earned little in the 2020-21 rise, and it loses when
stops fill much worse than assumed. Do not trade money you cannot lose.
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
from _short_side import ShortSideMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_LongShort(ShortSideMixin, LongBookMixin, CalibrationMixin, MakerMixin, NNNC_CS_ARO_KN_G03):
    DATA_VENUE = "binance_um"             # its models never mix with those trained on other exchanges' candles
    MK_ENTRY = True                       # a long is first offered as a resting order; unfilled after one bar it buys at the market
    MK_FALLBACK = True

    def _mk_log(self, rec: dict) -> None:
        """no research log files"""
