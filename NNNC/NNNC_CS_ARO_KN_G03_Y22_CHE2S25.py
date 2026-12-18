# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_Y22_CHE2S25: 082 option 3, HE2 with 0.25 x stakes while sma200 is BEAR (research/kraken_hold/opt3.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _bear_size import BearSizeMixin  # noqa: E402
from _crash_hold import CrashHoldMixin  # noqa: E402
from _mk_exec import MakerMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03_Y22 import NNNC_CS_ARO_KN_G03_Y22  # noqa: E402


class NNNC_CS_ARO_KN_G03_Y22_CHE2S25(BearSizeMixin, CrashHoldMixin, MakerMixin, NNNC_CS_ARO_KN_G03_Y22):
    BS_BEAR = "sma200"
    BS_SCALE = 0.25
    CH_ON = True
    MK_ENTRY = True
    MK_FALLBACK = True
    MODEL_KEY_IGNORED = BearSizeMixin.MODEL_KEY_IGNORED + CrashHoldMixin.MODEL_KEY_IGNORED + MakerMixin.MODEL_KEY_IGNORED
    MODEL_KEY_METHODS_IGNORED = (BearSizeMixin.MODEL_KEY_METHODS_IGNORED + CrashHoldMixin.MODEL_KEY_METHODS_IGNORED
                                 + MakerMixin.MODEL_KEY_METHODS_IGNORED)
