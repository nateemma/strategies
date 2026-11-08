# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""cs_aro, rolling-vol stake with the round 9 BTC-gated breadth recovery guard (research/rules_sandbox/nnnc_first_uses.json round_9)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_RV import NNNC_CS_ARO_RV


class NNNC_CS_ARO_RVT(NNNC_CS_ARO_RV):
    RV_GUARD = "recovery_btc"
