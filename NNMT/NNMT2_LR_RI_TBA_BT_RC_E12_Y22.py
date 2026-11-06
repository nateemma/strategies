# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""research/bear2022 fixes_e12 (research/bear2022/fixes_e12_preregistration.json): NNMT2_LR_RI_TBA_BT_Y22 + the seed-1 + seed-2 average (SeedEnsembleMixin) + fix 1, rolling rate cap at the averaged model's own rate
(NNMT/_bear_fixes.py). Post-model: NNMT2_LR_RI_TBA_BT_Y22's seed-1 and seed-2 weights."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from _bear_fixes import RateCapMixin, SeedEnsembleMixin
from NNMT2_LR_RI_TBA_BT_Y22 import NNMT2_LR_RI_TBA_BT_Y22


class NNMT2_LR_RI_TBA_BT_RC_E12_Y22(SeedEnsembleMixin, RateCapMixin, NNMT2_LR_RI_TBA_BT_Y22):
    RC_RATES_KEY = "rates_e12"  # the averaged model's own validation-tail rate (research/bear2022/rates_e12.py)
