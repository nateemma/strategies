# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""placebo same-bar selector: hash rank, seed 626 (feature 062, research/xsel/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _weight_sizer import WeightSizerMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_XS_PL06(WeightSizerMixin, NNNC_W_FREE):
    WEIGHT_TABLE = "research/xsel/results/weights_xsp06.feather"
