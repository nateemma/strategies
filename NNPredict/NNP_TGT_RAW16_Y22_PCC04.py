# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057h 2022 arm pcc04_22 (research/entry_q90/y2022.py; GENERATED)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _atr_sizer import AtrSizerMixin  # noqa: E402
from _q90_entry import Q90EntryMixin  # noqa: E402
from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNP_TGT_RAW16_Y22_PCC04(Q90EntryMixin, AtrSizerMixin, NNP_TGT_RAW16):
    ATR_WEIGHTS = (1.0, 1.0)
    ATR_LOG = str(Path(__file__).resolve().parents[1] / "research" / "entry_q90" / "logs" / "pcc04_22.jsonl")
    Q90_CUTS = {'20210101-20220331': 0.05539251, '20210101-20220629': 0.05744352, '20210101-20220927': 0.04472614}
    Q90_SOURCE = "placebo"
    Q90_PLACEBO_SHARE = 0.2134
    Q90_PLACEBO_SEED = 864
    Q90_CONFIRM = 2
