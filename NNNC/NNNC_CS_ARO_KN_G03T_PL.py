# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""073 g03 + tree study placebo (research/venue_kraken/preregistration_g03_tree.json): NNNC_CS_ARO_KN_G03_PL's random
agree draw, matched to the COMBINED arm's realised agree share per fold and seed (NNNC_CS_ARO_KN_G03T_PL_SHARE.py)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KN_G03_PL import NNNC_CS_ARO_KN_G03_PL  # noqa: E402


class NNNC_CS_ARO_KN_G03T_PL(NNNC_CS_ARO_KN_G03_PL):
    SHARE_MODULE = "NNNC_CS_ARO_KN_G03T_PL_SHARE"
