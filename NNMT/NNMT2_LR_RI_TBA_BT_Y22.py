"""research/bear2022 (descriptive): NNMT2_LR_RI_TBA_BT with its transition stand-in read from saved_data/transition_v2_y22/,
fitted on 2023-01-02..2026-09-07 only (research.nnmt.transition fit --fit-start 20230102), so neither the model nor the
stand-in saw the 2022 test era. Kept out of transition_v2/ so mainline never picks it as the newest cutoff. Post-model."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT


class NNMT2_LR_RI_TBA_BT_Y22(NNMT2_LR_RI_TBA_BT):
    TR_STANDIN_ROOT = "transition_v2_y22"
