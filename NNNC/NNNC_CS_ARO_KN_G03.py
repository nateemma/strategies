"""073 Phase B2 (research/venue_kraken/preregistration_phaseB.json): native Kraken cs_aro with the gbb label's move
threshold 0.02 -> 0.03 (MIN_BUY_GAIN_THRESHOLD and MIN_SELL_LOSS_THRESHOLD; both are model-key inputs -> own weights)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KN import NNNC_CS_ARO_KN  # noqa: E402


class NNNC_CS_ARO_KN_G03(NNNC_CS_ARO_KN):
    MIN_BUY_GAIN_THRESHOLD = 0.03
    MIN_SELL_LOSS_THRESHOLD = 0.03
