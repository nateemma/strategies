"""069: the model-type arms' classes (keys, classifier) and the tree's tail split."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

STRAT = Path(__file__).resolve().parents[3]
for p in (STRAT, STRAT / "NNNC", STRAT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _key(name):
    from evaluation.fingerprint import load_config, load_strategy_class
    from Framework import ModelKey as MK

    c = load_strategy_class(name)
    f = type(f"{name}_f06", (c,), {"MODEL_TRAIN_TIMERANGE": "20210101-20240624", "MODEL_SEED": 1,
                                   "__module__": c.__module__})
    return MK.key_hash(MK.resolve(f, load_config(STRAT / "config" / "config_wf.json")))


def test_tree_runs_aros_weights_and_lin_has_its_own():
    assert _key("NNNC_CS_TREE") == _key("NNNC_CS_ARO")
    assert _key("NNNC_CS_LIN") != _key("NNNC_CS_ARO")


def test_lin_is_ridge_and_tree_reads_its_own_scores():
    from evaluation.fingerprint import load_strategy_class

    assert load_strategy_class("NNNC_CS_LIN").classifier_type.name == "RIDGE"
    assert load_strategy_class("NNNC_CS_TREE").HGB_SIGNALS.name == "model_type_tree"


def test_tail_start_is_the_strategys_split_on_filled_candles():
    from research.model_type.tree.signals import tail_starts

    d = pd.date_range("2022-01-01", periods=100, freq="15min", tz="UTC")
    gappy = d.delete(range(10, 30))                          # freqtrade fills between the first and last candle
    t = tail_starts({"A": d, "B": gappy}, d[0], d[-1] + pd.Timedelta(minutes=15))
    assert t["A"] == d[80] and t["B"] == d[80]
