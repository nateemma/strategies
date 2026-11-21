# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""placebo sizer: seeded (pair, day) hash below 0.5, seed 617 (feature 061, research/wsizer/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _score_sizer import ScoreSizerMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_RS_PL07(ScoreSizerMixin, NNNC_W_FREE):
    SCORE_SOURCE = "placebo"
    SCORE_PLACEBO_SEED = 617
