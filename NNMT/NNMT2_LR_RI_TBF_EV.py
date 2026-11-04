"""041 follow-up arm (research/nnmt2/mt2f/preregistration.json), mt2fev: MT2F's weights, EV-ranked entries and exits
at the floored label's own barriers (BarrierExitMixin) -- mt2tev's design on MT2F. Post-model."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _barrier_exits import BarrierExitMixin
from NNMT2_LR_RI_TBE_EV import EVEntryMixin
from NNMT2_LR_RI_TBF import NNMT2_LR_RI_TBF


class NNMT2_LR_RI_TBF_EV(BarrierExitMixin, EVEntryMixin, NNMT2_LR_RI_TBF):
    pass
