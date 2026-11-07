# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""research/rules_sandbox/nnnc_first_uses.json: the 2022 readout of the NNNC rate cap, on plan_y22aro's model and settings
(its control ran with the in-profit add, so this class leaves HELD_PAIR_ADD as the base has it). Descriptive only."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _rate_cap import RateCapMixin
from NNNC_A_Raw_Open import NNNC_A_Raw_Open


class NNNC_A_Raw_Open_RC_Y22(RateCapMixin, NNNC_A_Raw_Open):
    RC_RATES_KEY = "rates_y22aro"
