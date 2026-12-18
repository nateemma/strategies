# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_Y22_MKE2: 082 option 1, 1-minute books (research/kraken_hold/opt1.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _mk_exec import MakerMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03_Y22 import NNNC_CS_ARO_KN_G03_Y22  # noqa: E402


class NNNC_CS_ARO_KN_G03_Y22_MKE2(MakerMixin, NNNC_CS_ARO_KN_G03_Y22):
    MK_ENTRY = True
    MK_FALLBACK = True
