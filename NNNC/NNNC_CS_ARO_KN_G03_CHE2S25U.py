# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_CHE2S25U: 097, HE2+S25 on a wider pair list with the fold's existing weights (research/pair_earn/pe.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _uni_model import UniverseModelMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03_CHE2S25 import NNNC_CS_ARO_KN_G03_CHE2S25  # noqa: E402


class NNNC_CS_ARO_KN_G03_CHE2S25U(UniverseModelMixin, NNNC_CS_ARO_KN_G03_CHE2S25):
    UM_TRAINED_CONFIG = 'user_data/strategies/config/config_wf_krk_mk.json'
    MODEL_KEY_IGNORED = UniverseModelMixin.MODEL_KEY_IGNORED + NNNC_CS_ARO_KN_G03_CHE2S25.MODEL_KEY_IGNORED
    MODEL_KEY_METHODS_IGNORED = UniverseModelMixin.MODEL_KEY_METHODS_IGNORED + NNNC_CS_ARO_KN_G03_CHE2S25.MODEL_KEY_METHODS_IGNORED
