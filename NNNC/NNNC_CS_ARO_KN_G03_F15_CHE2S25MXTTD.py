# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_F15_CHE2S25MXTTD: 090 exit-decision arm {'XD_TP': True, 'XD_TIME': True} on NNNC_CS_ARO_KN_G03_F15_CHE2S25MX (research/exit_dec/arm.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _exit_dec import ExitDecMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03_F15_CHE2S25MX import NNNC_CS_ARO_KN_G03_F15_CHE2S25MX  # noqa: E402


class NNNC_CS_ARO_KN_G03_F15_CHE2S25MXTTD(ExitDecMixin, NNNC_CS_ARO_KN_G03_F15_CHE2S25MX):
    XD_TP = True
    XD_TIME = True
    MODEL_KEY_IGNORED = ExitDecMixin.MODEL_KEY_IGNORED + NNNC_CS_ARO_KN_G03_F15_CHE2S25MX.MODEL_KEY_IGNORED
    MODEL_KEY_METHODS_IGNORED = ExitDecMixin.MODEL_KEY_METHODS_IGNORED + NNNC_CS_ARO_KN_G03_F15_CHE2S25MX.MODEL_KEY_METHODS_IGNORED
