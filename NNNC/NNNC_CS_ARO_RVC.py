# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""cs_aro, rolling-vol stake with the down-move guard and clip 0.8-1.25 (nnnc_first_uses.json round_7)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_RV import NNNC_CS_ARO_RV


class NNNC_CS_ARO_RVC(NNNC_CS_ARO_RV):
    RV_GUARD = "down"
    RV_CLIP = (0.8, 1.25)
