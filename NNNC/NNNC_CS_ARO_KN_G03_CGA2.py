# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Kraken g03 crash-entry guard A2 (research/kraken_maker/mk.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _crash_guard import CrashGuardMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03_CGA2(CrashGuardMixin, NNNC_CS_ARO_KN_G03):
    CG_DEF = 'A2'
