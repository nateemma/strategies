# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""E1 placebo base: skip entries at E1's realised cancel share (research/kraken_maker/mk.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _mk_exec import MakerMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03_MKPL(MakerMixin, NNNC_CS_ARO_KN_G03):
    MK_SHARE_MODULE = 'NNNC_CS_ARO_KN_G03_MKPL_SHARE'
