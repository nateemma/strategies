# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""placebo arm: the same stake rule on a seeded hash of the bar at the same share (feature 054, research/depth_sizer/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _depth_sizer import DepthSizerMixin  # noqa: E402
from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_D3_FREE_PLACEBO(DepthSizerMixin, NNNC_W_FREE):
    DEPTH_FEATURE = str(Path(__file__).resolve().parents[1] / "research" / "depth_gate" / "results" / "hist_depth.feather")
    DEPTH_SHARES = {
        '20210101-20230101': 0.25,
        '20210101-20230401': 0.4,
        '20210101-20230630': 0.423077,
        '20210101-20230928': 0.478261,
        '20210101-20231227': 0.340278,
        '20210101-20240326': 0.327068,
        '20210101-20240624': 0.366864,
        '20210101-20240922': 0.377309,
        '20210101-20241221': 0.329365,
        '20210101-20250321': 0.317114,
        '20210101-20250619': 0.30414,
        '20210101-20250917': 0.301738,
        '20210101-20251216': 0.235491,
        '20210101-20260316': 0.236126,
        '20210101-20260614': 0.227651,
    }
    DEPTH_SOURCE = "placebo"
