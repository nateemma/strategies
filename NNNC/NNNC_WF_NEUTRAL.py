# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""instrument arm: source 'none', must equal w_free (feature 060, research/wfilter/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _score_filter import ScoreFilterMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_WF_NEUTRAL(ScoreFilterMixin, NNNC_W_FREE):
    SCORE_SOURCE = "none"
