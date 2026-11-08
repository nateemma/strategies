# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""cs_aro, the round 7 breadth-guarded rolling stake x 0.5 where the guard is on (research/rules_sandbox/nnnc_first_uses.json round_10)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_RV import NNNC_CS_ARO_RV


class NNNC_CS_ARO_BDK(NNNC_CS_ARO_RV):
    RV_GUARD = "breadth"
    RV_DERISK = 0.5
