"""041 follow-up arm (research/nnmt2/mt2w/preregistration.json), mt2wev: MT2W's weights, EV-ranked entries and exits
at the label's own barriers (BarrierExitMixin) -- mt2tev's design on MT2W. Post-model."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _barrier_exits import BarrierExitMixin
from NNMT2_LR_RI_TBE_EV import EVEntryMixin
from NNMT2_LR_RI_TBW import NNMT2_LR_RI_TBW


class NNMT2_LR_RI_TBW_EV(BarrierExitMixin, EVEntryMixin, NNMT2_LR_RI_TBW):
    pass
