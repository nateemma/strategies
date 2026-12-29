# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_F15_CHE2S25VT_GL: NNNC_CS_ARO_KN_G03_F15_CHE2S25 with 104's volatility sizing and no maker exits (research/long_short/mxtest.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _vol_tilt import VolTiltMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03_F15_CHE2S25 import NNNC_CS_ARO_KN_G03_F15_CHE2S25  # noqa: E402


class NNNC_CS_ARO_KN_G03_F15_CHE2S25VT_GL(VolTiltMixin, NNNC_CS_ARO_KN_G03_F15_CHE2S25):
    VS_ON = True
    MODEL_KEY_IGNORED = VolTiltMixin.MODEL_KEY_IGNORED + NNNC_CS_ARO_KN_G03_F15_CHE2S25.MODEL_KEY_IGNORED
    MODEL_KEY_METHODS_IGNORED = VolTiltMixin.MODEL_KEY_METHODS_IGNORED + NNNC_CS_ARO_KN_G03_F15_CHE2S25.MODEL_KEY_METHODS_IGNORED
