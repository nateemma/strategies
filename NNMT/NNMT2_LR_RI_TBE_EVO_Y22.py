"""research/bear2022 (descriptive): mt2tevo (NNMT2_LR_RI_TBE_EVO) with its transition stand-in read from
saved_data/transition_v2_y22/ (fitted on 2023-01-02..2026-09-07 only), as NNMT2_LR_RI_TBA_BT_Y22 does for mt2b, so
neither the model nor the stand-in saw the 2022 test era. Post-model."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNMT2_LR_RI_TBE_EVO import NNMT2_LR_RI_TBE_EVO


class NNMT2_LR_RI_TBE_EVO_Y22(NNMT2_LR_RI_TBE_EVO):
    TR_STANDIN_ROOT = "transition_v2_y22"
