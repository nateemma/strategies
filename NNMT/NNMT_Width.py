# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""The NNMT width book (`NNMT_LR_RI_CS`) with a band-width cut and agree threshold learned in training instead of set by hand for each
period (specs/125-learned-width-numbers). Settings file: config/config_wf.json (its ten coins). See NNMT/README.md."""
import sys
from pathlib import Path

STRAT = Path(__file__).resolve().parents[1]
for _p in (STRAT, STRAT / "NNMT", STRAT / "NNNC", STRAT / "LongShort"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from _calibration import CalibrationMixin  # noqa: E402
from NNMT_LR_RI_CS import NNMT_LR_RI_CS  # noqa: E402


class NNMT_Width(CalibrationMixin, NNMT_LR_RI_CS):
    SIZER_THRESHOLDS = {}                 # the parent would put its hand-set threshold over the learned one

    def _learn_now(self) -> None:
        """The regime-transition stake scaler needs a stand-in fitted before the first candle: none exists before the training data.
        It changes stakes only, not the learned numbers, so the run that trains the model goes without it."""
        self.TR_UP_CELL = self.TR_DOWN_CELL = None
        super()._learn_now()
