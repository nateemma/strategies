"""073 story 2 (research/venue_kraken/preregistration_books.json): NNNC_CS_ARO_ALL3K unchanged, under its own name so the
binance.us control re-run has its own fold classes and records. Model key = NNNC_CS_ARO_ALL3K's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_ALL3K import NNNC_CS_ARO_ALL3K  # noqa: E402


class NNNC_CS_ARO_ALL3K_BUS(NNNC_CS_ARO_ALL3K):
    pass
