"""051 screen helpers on synthetic data."""
import numpy as np
import pandas as pd

from research.nonprice_gate import screen as G


def test_gate_bit_cut_and_undefined():
    b = G.gate_bit(np.array([0.5, 1.5, np.nan, 1.0]), "> 1")
    assert b.tolist() == [1, 0, -1, 1]
    assert G.gate_bit(np.array([74.0, 75.0]), ">= 75").tolist() == [1, 0]
    assert G.gate_bit(np.array([0.2, 0.4]), "> 1/3").tolist() == [1, 0]


def test_composite_sign_and_min_components():
    at = pd.DataFrame({"a": [1.0, 1.0, np.nan], "b": [0.0, 1.0, np.nan], "c": [1.0, 1.0, 1.0], "d": [1.0, 1.0, 1.0]})
    x = G.composite(at, {"a": 1, "b": -1, "c": 1, "d": 1})
    assert x[0] == 1.0                         # (1 + 1 + 1 + 1) / 4: b's rank 0 with sign -1 -> +1
    assert x[1] == 0.5                         # (1 - 1 + 1 + 1) / 4
    assert np.isnan(x[2])                      # only 2 components defined


def test_single_episode_flag():
    t = pd.to_datetime(["2022-01-10", "2022-05-10", "2022-05-11", "2023-02-01"], utc=True)
    tr = pd.DataFrame({"t": t, "era": ["E0", "E0", "E0", "early"], "net5": [-10.0, -50.0, -30.0, 5.0]})
    m = G.months(tr, np.array([0, 0, 0, 1], np.int8))
    assert m["by_month"]["2022-05"]["loss_avoided"] == 80.0
    assert m["single_episode"] and m["top_month_share"] == round(80 / 90, 3)
