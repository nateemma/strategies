# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""056i arm rt_b150: tgt_raw16 with the ATR% stake tilt (research/atr_sizer/build.py; GENERATED)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _atr_sizer import AtrSizerMixin  # noqa: E402
from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNP_TGT_RAW16_RT_B150(AtrSizerMixin, NNP_TGT_RAW16):
    ATR_CUTS = {
        '20210101-20221231': None,
        '20210101-20230331': None,
        '20210101-20230629': 0.00401643,
        '20210101-20230927': 0.00458313,
        '20210101-20231226': 0.0062963,
        '20210101-20240325': 0.00690123,
        '20210101-20240623': 0.00627954,
        '20210101-20240921': 0.00571349,
        '20210101-20241220': 0.00618516,
        '20210101-20250320': 0.00617481,
        '20210101-20250618': 0.00589116,
        '20210101-20250916': 0.00571674,
        '20210101-20251215': 0.00568813,
        '20210101-20260315': 0.00559249,
        '20210101-20260613': 0.005586,
    }
    ATR_LOG = str(Path(__file__).resolve().parents[1] / "research" / "atr_sizer" / "logs" / "rt_b150.jsonl")
    ATR_WEIGHTS = (1.0, 0.0)
    R_SOURCE = "table"
    R_TABLE = str(Path(__file__).resolve().parents[1] / "research" / "atr_sizer" / "results" / "r_table.feather")
