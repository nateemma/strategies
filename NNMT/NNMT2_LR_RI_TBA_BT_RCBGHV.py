# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""research/bear2022 fixes (research/bear2022/fixes_preregistration.json): NNMT2_LR_RI_TBA_BT + fixes 1 + 2 + 3 (NNMT/_bear_fixes.py).
Post-model: NNMT2_LR_RI_TBA_BT's weights."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from _bear_fixes import RateCapMixin, BtcBearGateMixin, HighVolStopMixin
from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT


class NNMT2_LR_RI_TBA_BT_RCBGHV(RateCapMixin, BtcBearGateMixin, HighVolStopMixin, NNMT2_LR_RI_TBA_BT):
    pass
