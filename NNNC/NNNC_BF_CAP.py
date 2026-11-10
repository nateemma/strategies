# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""052 bear fix arm bf_cap on NNNC_W_FREE (research/bear_fixes/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _bear_exits import CascadeCapMixin, ProfitLockMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_BF_CAP(ProfitLockMixin, CascadeCapMixin, NNNC_W_FREE):
    CASCADE_MIN_UNDERWATER = 3
    CASCADE_UNDERWATER = -0.03
