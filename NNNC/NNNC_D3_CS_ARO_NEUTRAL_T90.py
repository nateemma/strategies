# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""instrument arm: weights (1, 1) -- must equal cs_aro (054 step 2, research/depth_sizer/ref_book.py; GENERATED, preregistration_cs_aro.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _depth_sizer import DepthSizerMixin  # noqa: E402
from NNNC_CS_ARO import NNNC_CS_ARO  # noqa: E402


class NNNC_D3_CS_ARO_NEUTRAL_T90(DepthSizerMixin, NNNC_CS_ARO):
    DEPTH_FEATURE = str(Path(__file__).resolve().parents[1] / "research" / "depth_gate" / "results" / "hist_depth.feather")
    DEPTH_SHARE_FILE = str(Path(__file__).resolve().parents[1] / "research" / "depth_sizer" / "results" / "shares_t90_cs_aro.feather")
    DEPTH_WEIGHTS = (1.0, 1.0)
