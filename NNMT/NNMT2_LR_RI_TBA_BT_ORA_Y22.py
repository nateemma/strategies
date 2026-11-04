"""research/bear2022: the mt2b label oracle on the 2022 quarters, with NNMT2_LR_RI_TBA_BT_Y22's stand-in root. Post-model."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNMT2_LR_RI_TBA_BT_ORA import NNMT2_LR_RI_TBA_BT_ORA


class NNMT2_LR_RI_TBA_BT_ORA_Y22(NNMT2_LR_RI_TBA_BT_ORA):
    TR_STANDIN_ROOT = "transition_v2_y22"
