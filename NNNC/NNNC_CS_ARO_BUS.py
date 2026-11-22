"""073 story 2 (research/venue_kraken/preregistration_books.json): NNNC_CS_ARO unchanged, under its own name so the
binance.us control re-run has its own fold classes and records. Model key = NNNC_CS_ARO's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO import NNNC_CS_ARO  # noqa: E402


class NNNC_CS_ARO_BUS(NNNC_CS_ARO):
    pass
