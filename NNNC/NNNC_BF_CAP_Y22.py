# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""052 bear fix arm bf_cap_y22 on NNNC_W_FREE_Y22 (research/bear_fixes/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _bear_exits import CascadeCapMixin, ProfitLockMixin  # noqa: E402
from NNNC_W_FREE_Y22 import NNNC_W_FREE_Y22  # noqa: E402


class NNNC_BF_CAP_Y22(ProfitLockMixin, CascadeCapMixin, NNNC_W_FREE_Y22):
    CASCADE_MIN_UNDERWATER = 3
    CASCADE_UNDERWATER = -0.03
