# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_Y22_CHM: 082 option 1, 1-minute books (research/kraken_hold/opt1.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _crash_hold import CrashHoldMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03_Y22 import NNNC_CS_ARO_KN_G03_Y22  # noqa: E402


class NNNC_CS_ARO_KN_G03_Y22_CHM(CrashHoldMixin, NNNC_CS_ARO_KN_G03_Y22):
    CH_ON = True
