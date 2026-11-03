# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up arm (research/nnmt2/mt2tx/preregistration.json), mt2bx: MT2B's entries (attribution): NNMT2_LR_RI_TBA_BT + exits at the triple-barrier
label's own barriers (BarrierExitMixin: +-4 x ATR14 from the signal close, 48-bar timeout). Post-model: NNMT2_LR_RI_TBA_BT's weights."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _barrier_exits import BarrierExitMixin
from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT


class NNMT2_LR_RI_TBA_BT_BX(BarrierExitMixin, NNMT2_LR_RI_TBA_BT):
    pass
