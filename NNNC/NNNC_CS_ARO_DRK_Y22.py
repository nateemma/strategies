# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_RV_Y22 with the round 10 breadth de-risk alone (no rolling vol). Descriptive 2022 run."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_RV_Y22 import NNNC_CS_ARO_RV_Y22


class NNNC_CS_ARO_DRK_Y22(NNNC_CS_ARO_RV_Y22):
    RV_GUARD = "breadth"
    RV_DERISK = 0.5
    RV_VOL = False
