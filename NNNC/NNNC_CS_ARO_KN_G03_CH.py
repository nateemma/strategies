# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Kraken g03 crash-entry hold H: crash entries keep the -27 % backstop after the grace window (research/kraken_maker/mk.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _crash_hold import CrashHoldMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03_CH(CrashHoldMixin, NNNC_CS_ARO_KN_G03):
    CH_ON = True
