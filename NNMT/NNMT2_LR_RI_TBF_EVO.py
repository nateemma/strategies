"""041 follow-up arm (research/nnmt2/mt2f/preregistration.json), mt2fevo: MT2F's weights, EV-ranked entries
(EVEntryMixin on the floored barrier) with the base's own exits -- mt2tevo's design on MT2F. Post-model."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNMT2_LR_RI_TBE_EV import EVEntryMixin
from NNMT2_LR_RI_TBF import NNMT2_LR_RI_TBF


class NNMT2_LR_RI_TBF_EVO(EVEntryMixin, NNMT2_LR_RI_TBF):
    pass
