# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Kraken g03 crash exposure S: half stake (0.5) at A1-flagged signal bars (research/kraken_maker/mk.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _crash_expo import CrashExposureMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402


class NNNC_CS_ARO_KN_G03_CES(CrashExposureMixin, NNNC_CS_ARO_KN_G03):
    CE_MODE = 'S'
    CE_SCALE = 0.5
    CE_K = 3
