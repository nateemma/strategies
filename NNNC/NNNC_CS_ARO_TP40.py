"""073 A5b (research/venue_kraken/preregistration_phaseA.json b_take_profit): NNNC_CS_ARO on Kraken candles with
cexit_take_profit = 0.04 (current 0.022). The value comes from the plan's params snapshot; the class exists so the arm
has its own fold classes and records. Model key = NNNC_CS_ARO's (exit params are not key inputs)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KRK import NNNC_CS_ARO_KRK  # noqa: E402


class NNNC_CS_ARO_TP40(NNNC_CS_ARO_KRK):
    pass
