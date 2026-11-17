# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057 M2: the 056q bb_width + volreg book on the f08 per-fold-scaler weights (GENERATED)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _atr_sizer import AtrSizerMixin  # noqa: E402
from NNP_TGT_RAW16_FS08 import NNP_TGT_RAW16_FS08  # noqa: E402


class NNP_TGT_RAW16_BWV_FS08(AtrSizerMixin, NNP_TGT_RAW16_FS08):
    ATR_CUTS = {'20210101-20241220': 0.04932}
    ATR_LOG = str(Path(__file__).resolve().parents[1] / "research" / "atr_sizer" / "logs" / "bwv_fs08.jsonl")
    ATR_WEIGHTS = (1.0, 0.0)
    ATR_SOURCE = "bbw_volreg"
    VOLREG_CUT = 1.033196702052918
