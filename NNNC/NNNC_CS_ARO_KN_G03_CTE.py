# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Kraken g03 crash timing E: backstop -0.15 for entries in the first 2 h of a crash (research/kraken_maker/mk.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _crash_timing import CrashTimingMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03_CTE(CrashTimingMixin, NNNC_CS_ARO_KN_G03):
    CT_EARLY_H = 2.0
    CT_LEVEL = -0.15
