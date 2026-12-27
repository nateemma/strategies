# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Evaluate a fold's existing weights on a wider pair list (research/pair_earn/preregistration.json, study 097).

The model key includes the pairs the weights were trained on. This class looks the weights up under the training pair
list (UM_TRAINED_CONFIG) while the run trades its own list. It never trains: missing weights stop the run.
"""
from pathlib import Path

import rapidjson
from freqtrade.configuration.load_config import CONFIG_PARSE_MODE

ROOT = Path(__file__).resolve().parents[3]


def trained_pairs(config: str) -> list:
    txt = (ROOT / config).read_text()
    return rapidjson.loads(txt, parse_mode=CONFIG_PARSE_MODE)["exchange"]["pair_whitelist"]


class UniverseModelMixin:
    UM_TRAINED_CONFIG = None
    MODEL_KEY_IGNORED = ("UM_TRAINED_CONFIG",)
    MODEL_KEY_METHODS_IGNORED = ("get_model_path",)

    def get_model_path(self) -> str:
        if getattr(self, "_model_location", None) is None:
            from Framework import ModelKey as MK

            cfg = {**self.config, "exchange": {**self.config["exchange"], "pair_whitelist": trained_pairs(self.UM_TRAINED_CONFIG)}}
            loc = MK.locate_for(type(self), cfg, type(self).__name__, storage=self.get_storage_location())
            if loc.kind in ("absent", "mainline-absent"):
                raise MK.ModelMissing(f"{type(self).__name__}: no weights for the training pair list; this class never trains")
            MK.check_manifest(loc)
            self._model_location = loc
        return self._model_location.path
