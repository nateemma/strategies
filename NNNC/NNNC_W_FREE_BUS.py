"""073 story 2 (research/venue_kraken/preregistration_books.json): NNNC_W_FREE unchanged, under its own name so the
binance.us control re-run has its own fold classes and records. Model key = NNNC_W_FREE's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_W_FREE_BUS(NNNC_W_FREE):
    pass
