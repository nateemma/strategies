# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""research/rules_sandbox/nnnc_first_uses.json: NNNC_A_Raw_Open + the rate cap (NNNC/_rate_cap.py). Post-model: the
control's weights. HELD_PAIR_ADD None, as wf_aro_g24 ran."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _rate_cap import RateCapMixin
from NNNC_A_Raw_Open import NNNC_A_Raw_Open


class NNNC_A_Raw_Open_RC(RateCapMixin, NNNC_A_Raw_Open):
    HELD_PAIR_ADD = None
