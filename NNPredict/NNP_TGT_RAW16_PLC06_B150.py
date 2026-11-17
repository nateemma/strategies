# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""056i arm plc06_b150: tgt_raw16 with the ATR% stake tilt (research/atr_sizer/build.py; GENERATED)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _atr_sizer import AtrSizerMixin  # noqa: E402
from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNP_TGT_RAW16_PLC06_B150(AtrSizerMixin, NNP_TGT_RAW16):
    ATR_CUTS = {
        '20210101-20221231': None,
        '20210101-20230331': None,
        '20210101-20230629': 0.05094,
        '20210101-20230927': 0.04901,
        '20210101-20231226': 0.04834,
        '20210101-20240325': 0.04878,
        '20210101-20240623': 0.04873,
        '20210101-20240921': 0.0489,
        '20210101-20241220': 0.04932,
        '20210101-20250320': 0.04977,
        '20210101-20250618': 0.04941,
        '20210101-20250916': 0.04887,
        '20210101-20251215': 0.04966,
        '20210101-20260315': 0.0498,
        '20210101-20260613': 0.04969,
    }
    ATR_LOG = str(Path(__file__).resolve().parents[1] / "research" / "atr_sizer" / "logs" / "plc06_b150.jsonl")
    ATR_WEIGHTS = (1.0, 0.0)
    ATR_SOURCE = "bbw_volreg"
    VOLREG_CUT = 1.033196702052918
    CASCADE_SOURCE = "placebo"
    CASCADE_PLACEBO_SHARE = 0.23
    CASCADE_W = 2.0
    CASCADE_PLACEBO_SEED = 606
