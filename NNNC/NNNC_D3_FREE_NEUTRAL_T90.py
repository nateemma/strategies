# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""instrument arm: NNNC_D3_FREE_T90 with weights (1, 1) -- must equal w_free (feature 054, research/depth_sizer/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _depth_sizer import DepthSizerMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_D3_FREE_NEUTRAL_T90(DepthSizerMixin, NNNC_W_FREE):
    DEPTH_FEATURE = str(Path(__file__).resolve().parents[1] / "research" / "depth_gate" / "results" / "hist_depth.feather")
    DEPTH_SHARE_FILE = str(Path(__file__).resolve().parents[1] / "research" / "depth_sizer" / "results" / "shares_t90.feather")
    DEPTH_WEIGHTS = (1.0, 1.0)
