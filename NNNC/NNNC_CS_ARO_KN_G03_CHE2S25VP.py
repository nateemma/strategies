# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNNC_CS_ARO_KN_G03_CHE2S25VP: 107, HE2+S25 with weights trained on the fold's wide pair list (research/vol_pairs/vp.py; GENERATED)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _uni_model import UniverseModelMixin  # noqa: E402
from NNNC_CS_ARO_KN_G03_CHE2S25 import NNNC_CS_ARO_KN_G03_CHE2S25  # noqa: E402

TRAINED = {'20210101-20230101': 'user_data/strategies/config/config_wf_krk_uni_f00.json',
 '20210101-20230401': 'user_data/strategies/config/config_wf_krk_uni_f01.json',
 '20210101-20230630': 'user_data/strategies/config/config_wf_krk_uni_f02.json',
 '20210101-20230928': 'user_data/strategies/config/config_wf_krk_uni_f03.json',
 '20210101-20231227': 'user_data/strategies/config/config_wf_krk_uni_f04.json',
 '20210101-20240326': 'user_data/strategies/config/config_wf_krk_uni_f05.json',
 '20210101-20240624': 'user_data/strategies/config/config_wf_krk_uni_f06.json',
 '20210101-20240922': 'user_data/strategies/config/config_wf_krk_uni_f07.json',
 '20210101-20241221': 'user_data/strategies/config/config_wf_krk_uni_f08.json',
 '20210101-20250321': 'user_data/strategies/config/config_wf_krk_uni_f09.json',
 '20210101-20250619': 'user_data/strategies/config/config_wf_krk_uni_f10.json',
 '20210101-20250917': 'user_data/strategies/config/config_wf_krk_uni_f11.json',
 '20210101-20251216': 'user_data/strategies/config/config_wf_krk_uni_f12.json',
 '20210101-20260316': 'user_data/strategies/config/config_wf_krk_uni_f13.json',
 '20210101-20260614': 'user_data/strategies/config/config_wf_krk_uni_f14.json'}


class NNNC_CS_ARO_KN_G03_CHE2S25VP(UniverseModelMixin, NNNC_CS_ARO_KN_G03_CHE2S25):
    MODEL_KEY_IGNORED = UniverseModelMixin.MODEL_KEY_IGNORED + NNNC_CS_ARO_KN_G03_CHE2S25.MODEL_KEY_IGNORED
    MODEL_KEY_METHODS_IGNORED = UniverseModelMixin.MODEL_KEY_METHODS_IGNORED + NNNC_CS_ARO_KN_G03_CHE2S25.MODEL_KEY_METHODS_IGNORED

    def get_model_path(self) -> str:
        self.UM_TRAINED_CONFIG = TRAINED[self.MODEL_TRAIN_TIMERANGE]
        return super().get_model_path()
