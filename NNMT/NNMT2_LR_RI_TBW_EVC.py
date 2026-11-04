"""041 follow-up arm (research/nnmt2/mt2wfix/preregistration.json), mt2wcap: mt2wevo with the EV barrier term capped at 3%
(about mt2b's median entry barrier). MT2W's weights (key = NNMT2_LR_RI_TBW's),
the base's own exits, threshold re-picked at MT2B's rate. Post-model."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNMT2_LR_RI_TBW import NNMT2_LR_RI_TBW
from NNMT2_LR_RI_TBE_EV import EVEntryMixin


class NNMT2_LR_RI_TBW_EVC(EVEntryMixin, NNMT2_LR_RI_TBW):
    EV_W_CAP = 0.03
