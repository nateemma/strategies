"""041 follow-up arm (research/nnmt2/mt2w/preregistration.json), mt2wevo: MT2W's weights, EV-ranked entries
(EVEntryMixin on MT2T's barrier) with the base's own exits -- mt2tevo's design on MT2W. Post-model."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNMT2_LR_RI_TBE_EV import EVEntryMixin
from NNMT2_LR_RI_TBW import NNMT2_LR_RI_TBW


class NNMT2_LR_RI_TBW_EVO(EVEntryMixin, NNMT2_LR_RI_TBW):
    pass
