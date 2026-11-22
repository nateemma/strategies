"""073 Phase B1: cs_aro_all3k on the NATIVE Kraken cs_aro models (same key as NNNC_CS_ARO_KN: DATA_VENUE='kraken')."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_ALL3K import NNNC_CS_ARO_ALL3K  # noqa: E402


class NNNC_CS_ARO_ALL3K_KN(NNNC_CS_ARO_ALL3K):
    DATA_VENUE = "kraken"
    MODEL_KEY_ATTRIBUTES = ("DATA_VENUE",)
