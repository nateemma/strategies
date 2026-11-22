"""073 A5a reference: cs_aro unchanged (sizer at share 0.5) with thresholds re-picked on the Kraken training tails.
Model key = NNNC_CS_ARO's."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO import NNNC_CS_ARO  # noqa: E402


class NNNC_CS_ARO_RP50(NNNC_CS_ARO):
    pass
