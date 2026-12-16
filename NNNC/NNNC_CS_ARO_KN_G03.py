"""073 Phase B2 (research/venue_kraken/preregistration_phaseB.json): native Kraken cs_aro with the gbb label's move
threshold 0.02 -> 0.03 (MIN_BUY_GAIN_THRESHOLD and MIN_SELL_LOSS_THRESHOLD; both are model-key inputs -> own weights)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KN import NNNC_CS_ARO_KN  # noqa: E402


class NNNC_CS_ARO_KN_G03(NNNC_CS_ARO_KN):
    MIN_BUY_GAIN_THRESHOLD = 0.03
    MIN_SELL_LOSS_THRESHOLD = 0.03
    # B4 mainline (no MODEL_TRAIN_TIMERANGE -> key None). The model is trained through 2026-09-07 (= f15's window), so
    # the causal cut is f14's MATCHED cut 0.0944, as the f15 blind fold used (fold i uses fold i-1's matched cut).
    # Was WIDTH_CUTS["20210101-20260614"] = 0.0784 (f13's matched cut, one fold early); changed by the user 2026-12-16.
    # Not a model-key input.
    WIDTH_CUTS = {**NNNC_CS_ARO_KN.WIDTH_CUTS, None: 0.09443291685409393}
