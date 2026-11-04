"""research/bear2022 A/B: TrainExcludeMixin drops the declared rows before the parent's prepare_training_data, and the
N22 arm has its own model key while mt2b's is unchanged."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT / "NNMT"), str(STRAT), str(STRAT / "evaluation")]


def test_rows_dropped_before_parent():
    from _train_exclude import TrainExcludeMixin

    seen = {}

    class Base:
        def prepare_training_data(self, dataframes, labels_list, norm=True, pair_names=None):
            seen["frames"], seen["labels"] = dataframes, labels_list
            return "ok"

    class S(TrainExcludeMixin, Base):
        TRAIN_EXCLUDE = ("2022-01-01", "2023-01-01")

    d = pd.date_range("2021-12-31", "2023-01-02", freq="6h", tz="UTC")
    df = pd.DataFrame({"date": d, "x": np.arange(len(d))})
    lab = {"trading": np.arange(len(d)) % 2, "signal": np.arange(len(d) - 3)}  # shorter: aligned from the start
    assert S().prepare_training_data([df], [lab], pair_names=["A/USDT"]) == "ok"
    f, l = seen["frames"][0], seen["labels"][0]
    n = len(d) - 3
    keep = ~((d[:n] >= "2022-01-01") & (d[:n] < "2023-01-01"))
    assert len(f) == keep.sum() == len(l["trading"]) == len(l["signal"])
    assert not ((f["date"] >= "2022-01-01") & (f["date"] < "2023-01-01")).any()
    assert (f["x"].to_numpy() == np.arange(n)[keep]).all() and (l["signal"] == np.arange(n)[keep]).all()

    class Off(TrainExcludeMixin, Base):
        pass

    Off().prepare_training_data([df], [lab])
    assert seen["frames"][0] is df  # None = untouched


def test_keys():
    from evaluation.fingerprint import load_config
    from Framework import ModelKey as MK
    from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT as B
    from NNMT2_LR_RI_TBA_BT_N22 import NNMT2_LR_RI_TBA_BT_N22 as N

    cfg = load_config(STRAT / "config" / "config_wf.json")

    def key(cls):
        k = type(f"{cls.__name__}_k", (cls,), {"MODEL_TRAIN_TIMERANGE": "20210101-20230101", "MODEL_SEED": 1,
                                               "__module__": cls.__module__})
        return MK.locate_for(k, cfg, k.__name__).hash

    assert key(B) == "d758d60b5819892e" and key(N) != key(B)
