# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_Y22_CHE2S25MX: 086 maker exits with a taker fallback on NNNC_CS_ARO_KN_G03_Y22_CHE2S25 (research/kraken_mx/mx.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _mk_exit import MakerExitMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03_Y22_CHE2S25 import NNNC_CS_ARO_KN_G03_Y22_CHE2S25  # noqa: E402


class NNNC_CS_ARO_KN_G03_Y22_CHE2S25MX(MakerExitMixin, NNNC_CS_ARO_KN_G03_Y22_CHE2S25):
    MX_ON = True
    MODEL_KEY_IGNORED = MakerExitMixin.MODEL_KEY_IGNORED + NNNC_CS_ARO_KN_G03_Y22_CHE2S25.MODEL_KEY_IGNORED
    MODEL_KEY_METHODS_IGNORED = MakerExitMixin.MODEL_KEY_METHODS_IGNORED + NNNC_CS_ARO_KN_G03_Y22_CHE2S25.MODEL_KEY_METHODS_IGNORED
