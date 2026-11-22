"""073 A1 (research/venue_kraken/preregistration_phaseA.json): NNNC_CS_ARO unchanged, own name for the binance.us $50k control.
Model key = NNNC_CS_ARO's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO import NNNC_CS_ARO  # noqa: E402


class NNNC_CS_ARO_B50(NNNC_CS_ARO):
    pass
