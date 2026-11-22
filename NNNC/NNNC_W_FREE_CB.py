"""071 venue-price test (research/venue_price/preregistration.json): NNNC_W_FREE unchanged, under its own name so the
Coinbase-priced run (config_wf_b150w_cb.json) has its own fold classes and records. Model key = NNNC_W_FREE's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_W_FREE import NNNC_W_FREE  # noqa: E402


class NNNC_W_FREE_CB(NNNC_W_FREE):
    pass
