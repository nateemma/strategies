# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057e arm pcc04_b150 (research/entry_q90/arms.py; GENERATED)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _atr_sizer import AtrSizerMixin  # noqa: E402
from _q90_entry import Q90EntryMixin  # noqa: E402
from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNP_TGT_RAW16_PCC04_B150(Q90EntryMixin, AtrSizerMixin, NNP_TGT_RAW16):
    ATR_WEIGHTS = (1.0, 1.0)
    ATR_LOG = str(Path(__file__).resolve().parents[1] / "research" / "entry_q90" / "logs" / "pcc04_b150.jsonl")
    Q90_CUTS = {'20210101-20230629': 0.05518448, '20210101-20230927': 0.06993448, '20210101-20231226': 0.04409805, '20210101-20240325': 0.050295, '20210101-20240623': 0.05646496, '20210101-20240921': 0.07018489, '20210101-20241220': 0.0744514, '20210101-20250320': 0.07874107, '20210101-20250618': 0.08986973, '20210101-20250916': 0.0830241, '20210101-20251215': 0.07651377, '20210101-20260315': 0.08441206, '20210101-20260613': 0.08835198, '20210101-20260906': 0.06892058}
    Q90_SOURCE = "placebo"
    Q90_PLACEBO_SHARE = 0.2134
    Q90_PLACEBO_SEED = 844
    Q90_CONFIRM = 2
