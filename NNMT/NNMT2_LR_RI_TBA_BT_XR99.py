# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""research/bear2022 option 3 (research/bear2022/fixes_xr_preregistration.json): NNMT2_LR_RI_TBA_BT + the cross-sectional rank cap
at K = 99 (NNMT/_bear_fixes.py RankCapMixin). Post-model: NNMT2_LR_RI_TBA_BT's weights. NULL arm (instrument): K above the pair count, must equal the base byte for byte."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from _bear_fixes import RankCapMixin
from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT


class NNMT2_LR_RI_TBA_BT_XR99(RankCapMixin, NNMT2_LR_RI_TBA_BT):
    XR_K = 99
