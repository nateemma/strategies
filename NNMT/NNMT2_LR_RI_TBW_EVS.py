"""041 follow-up arm (research/nnmt2/mt2wfix/preregistration.json), mt2wspk: mt2wevo with no entry where ATR14/close is above
the 90th percentile of the pair's previous 7 days. MT2W's weights (key = NNMT2_LR_RI_TBW's),
the base's own exits, threshold re-picked at MT2B's rate. Post-model."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNMT2_LR_RI_TBW import NNMT2_LR_RI_TBW
from NNMT2_LR_RI_TBE_EV import EVEntryMixin


class NNMT2_LR_RI_TBW_EVS(EVEntryMixin, NNMT2_LR_RI_TBW):
    EV_SPIKE = {"window": 672, "q": 0.9}
