"""073 Phase B (research/venue_kraken/preregistration_phaseB.json): cs_aro trained NATIVELY on Kraken candles
(config_wf_krk.json -> --datadir user_data/data/kraken_priced). DATA_VENUE is a model-key input on this class only, so
its weights get their own key and can never collide with, load, or overwrite the binance.us NNNC_CS_ARO weights."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO import NNNC_CS_ARO  # noqa: E402


class NNNC_CS_ARO_KN(NNNC_CS_ARO):
    DATA_VENUE = "kraken"
    MODEL_KEY_ATTRIBUTES = ("DATA_VENUE",)
