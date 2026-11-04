# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up arm (research/nnmt2/mt2tevo/preregistration.json), mt2tevo: mt2tev's EV-ranked entries (EVEntryMixin,
same per-fold thresholds) with NNMT2_LR_RI_TBE's own exits -- mt2b's exit set. Post-model: NNMT2_LR_RI_TBE's weights."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE
from NNMT2_LR_RI_TBE_EV import EVEntryMixin


class NNMT2_LR_RI_TBE_EVO(EVEntryMixin, NNMT2_LR_RI_TBE):
    pass
