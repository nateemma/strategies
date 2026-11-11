# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""joint depth x burst sizer on w_free (feature 054, research/depth_sizer/build.py; GENERATED, preregistration.json)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _depth_sizer import DepthSizerMixin  # noqa: E402
from NNNC_BS_FREE import NNNC_BS_FREE  # noqa: E402


class NNNC_D3BS_FREE(DepthSizerMixin, NNNC_BS_FREE):
    DEPTH_FEATURE = str(Path(__file__).resolve().parents[1] / "research" / "depth_gate" / "results" / "hist_depth.feather")
    DEPTH_JOINT = {
        '20210101-20230101': (0.25, 0.244186, 0.061046),
        '20210101-20230401': (0.4, 0.266667, 0.2),
        '20210101-20230630': (0.423077, 0.442308, 0.307692),
        '20210101-20230928': (0.478261, 0.42029, 0.318841),
        '20210101-20231227': (0.340278, 0.326389, 0.256944),
        '20210101-20240326': (0.327068, 0.304511, 0.218045),
        '20210101-20240624': (0.366864, 0.322485, 0.233728),
        '20210101-20240922': (0.377309, 0.324538, 0.240106),
        '20210101-20241221': (0.329365, 0.311508, 0.214286),
        '20210101-20250321': (0.317114, 0.290268, 0.194631),
        '20210101-20250619': (0.30414, 0.283439, 0.187898),
        '20210101-20250917': (0.301738, 0.28278, 0.186414),
        '20210101-20251216': (0.235491, 0.279018, 0.141741),
        '20210101-20260316': (0.236126, 0.277476, 0.141458),
        '20210101-20260614': (0.227651, 0.278586, 0.136175),
    }
    DEPTH_WITH_BURST = True
