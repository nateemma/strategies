# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""the burst sizer on the 2022 width book (E0, descriptive model side) (feature 046, research/burst_sizer/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _burst_sizer import BurstSizerMixin  # noqa: E402
from NNNC_W_FREE_Y22 import NNNC_W_FREE_Y22  # noqa: E402


class NNNC_BS_FREE_Y22(BurstSizerMixin, NNNC_W_FREE_Y22):
    BURST_SHARES = {
        '20210101-20230101': 0.244186,
        '20210101-20230401': 0.244733,
        '20210101-20230630': 0.259939,
        '20210101-20230928': 0.262295,
        '20210101-20231227': 0.260054,
        '20210101-20240326': 0.262673,
        '20210101-20240624': 0.27234,
        '20210101-20240922': 0.275229,
        '20210101-20241221': 0.275113,
        '20210101-20250321': 0.267335,
        '20210101-20250619': 0.264443,
        '20210101-20250917': 0.264182,
        '20210101-20251216': 0.265197,
        '20210101-20260316': 0.264474,
        '20210101-20260614': 0.265515,
        '20230102-20260907': 0.25,
    }
