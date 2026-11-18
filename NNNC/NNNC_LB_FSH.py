# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057 group B+ (research/model_check/build_bc.py; GENERATED): FSH, LabelMethod 10, the label function's
defaults. Everything else is 034's recipe: `NNNC_A_Raw_Open` (ARO) with the family pinned to reversion."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from freqtrade.strategy import DecimalParameter
from LabelParamsMixin import LabelParamsMixin
from NNNC_A_Raw_Open import NNNC_A_Raw_Open


class NNNC_LB_FSH(LabelParamsMixin, NNNC_A_Raw_Open):
    MODEL_ENTRY_FAMILY = "reversion"
    TRAINING_TYPE = 10
    LABEL_PARAMS = {}
    LABEL_PARAMS_SELL = None
    prediction_threshold = DecimalParameter(0.0, 1.0, default=0.5, decimals=4, space="buy",
                                            load=True, optimize=False)
