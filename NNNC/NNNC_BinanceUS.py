# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""The binance.us width book with the largest recorded profit (`NNNC_CS_ARO_ALL3K`), with a band-width cut and agree threshold learned in training instead of set
by hand for each period (specs/125-learned-width-numbers). Settings file: config/config_wf.json (its ten coins). See NNNC/README.md."""
import sys
from pathlib import Path

STRAT = Path(__file__).resolve().parents[1]
for _p in (STRAT, STRAT / "NNNC", STRAT / "LongShort"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from _calibration import CalibrationMixin  # noqa: E402
from NNNC_CS_ARO_ALL3K import NNNC_CS_ARO_ALL3K  # noqa: E402


class NNNC_BinanceUS(CalibrationMixin, NNNC_CS_ARO_ALL3K):
    pass
