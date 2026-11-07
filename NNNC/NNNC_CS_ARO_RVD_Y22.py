# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_RV_Y22 with round 6's down-move guard (research/rules_sandbox/nnnc_first_uses.json round_6, option 2):
no up-weight when the pair's own 96-bar return is negative. Descriptive 2022 run."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_RV_Y22 import NNNC_CS_ARO_RV_Y22


class NNNC_CS_ARO_RVD_Y22(NNNC_CS_ARO_RV_Y22):
    RV_GUARD = "down"
