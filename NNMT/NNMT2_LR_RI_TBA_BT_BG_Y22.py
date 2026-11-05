# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""research/bear2022 fixes (research/bear2022/fixes_preregistration.json): NNMT2_LR_RI_TBA_BT_Y22 + fix 2, BTC bear gate (NNMT/_bear_fixes.py).
Post-model: NNMT2_LR_RI_TBA_BT_Y22's weights."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from _bear_fixes import BtcBearGateMixin
from NNMT2_LR_RI_TBA_BT_Y22 import NNMT2_LR_RI_TBA_BT_Y22


class NNMT2_LR_RI_TBA_BT_BG_Y22(BtcBearGateMixin, NNMT2_LR_RI_TBA_BT_Y22):
    pass
