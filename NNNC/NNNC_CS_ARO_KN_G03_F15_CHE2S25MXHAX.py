# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_F15_CHE2S25MXHAX: 089 exit variant XV_HOLD_ALL on NNNC_CS_ARO_KN_G03_F15_CHE2S25MX (research/exit_bound/xb.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _exit_variant import ExitVariantMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03_F15_CHE2S25MX import NNNC_CS_ARO_KN_G03_F15_CHE2S25MX  # noqa: E402


class NNNC_CS_ARO_KN_G03_F15_CHE2S25MXHAX(ExitVariantMixin, NNNC_CS_ARO_KN_G03_F15_CHE2S25MX):
    XV_HOLD_ALL = True
    MODEL_KEY_IGNORED = ExitVariantMixin.MODEL_KEY_IGNORED + NNNC_CS_ARO_KN_G03_F15_CHE2S25MX.MODEL_KEY_IGNORED
    MODEL_KEY_METHODS_IGNORED = ExitVariantMixin.MODEL_KEY_METHODS_IGNORED + NNNC_CS_ARO_KN_G03_F15_CHE2S25MX.MODEL_KEY_METHODS_IGNORED
