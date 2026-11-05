# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""research/bear2022 fixes2 (research/bear2022/fixes2_preregistration.json): NNMT2_LR_RI_TBA_BT_Y22 + the rolling rate cap
at half its rate (NNMT/_bear_fixes.py RateCapMixin, RC_RATE_SCALE 0.5). Post-model: NNMT2_LR_RI_TBA_BT_Y22's weights."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from _bear_fixes import RateCapMixin
from NNMT2_LR_RI_TBA_BT_Y22 import NNMT2_LR_RI_TBA_BT_Y22


class NNMT2_LR_RI_TBA_BT_RCH_Y22(RateCapMixin, NNMT2_LR_RI_TBA_BT_Y22):
    RC_RATE_SCALE = 0.5
