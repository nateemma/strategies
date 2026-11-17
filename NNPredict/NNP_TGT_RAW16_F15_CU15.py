# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""056i arm cu1515: tgt_raw16 with the ATR% stake tilt (research/atr_sizer/build.py; GENERATED)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _atr_sizer import AtrSizerMixin  # noqa: E402
from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNP_TGT_RAW16_F15_CU15(AtrSizerMixin, NNP_TGT_RAW16):
    ATR_CUTS = {
        '20210101-20260906': 0.04955,
    }
    ATR_LOG = str(Path(__file__).resolve().parents[1] / "research" / "atr_sizer" / "logs" / "cu1515.jsonl")
    ATR_WEIGHTS = (1.0, 0.0)
    ATR_SOURCE = "bbw_volreg"
    VOLREG_CUT = 1.033196702052918
    CASCADE_SOURCE = "count"
    CASCADE_K = 3
    CASCADE_W = 1.5
