"""062: the weight-sizer mixin (NNNC/_weight_sizer.py), the same-bar selector weights, the arms' model keys."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

STRAT = Path(__file__).resolve().parents[3]
for p in (STRAT, STRAT / "NNNC"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _weight_sizer import WeightSizerMixin, tag_weight  # noqa: E402

N = 300
DATES = pd.date_range("2024-01-01", periods=N, freq="15min", tz="UTC")


class _Book:
    def get_entry_conditions(self, dataframe):
        m = (np.arange(len(dataframe)) % 3) == 0
        self._st_tags = np.where(m, "reversion:gbb", "").astype(object)
        return pd.Series(m, index=dataframe.index)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, *a, **kw):
        return proposed_stake


def _arm(tmp_path, weights=None):
    path = ""
    if weights is not None:
        path = str(tmp_path / "w.feather")
        pd.DataFrame({"pair": "AAA/USDT", "date": DATES, "weight": weights}).to_feather(path)
    a = type("Arm", (WeightSizerMixin, _Book), {"WEIGHT_TABLE": path})()
    a.curr_pair = "AAA/USDT"
    return a


def test_entries_unchanged_tags_and_stake(tmp_path):
    w = np.where(np.arange(N) % 2 == 0, 4 / 3, 2 / 3)
    a, b = _arm(tmp_path, w), _Book()
    df = pd.DataFrame({"date": DATES})
    assert (a.get_entry_conditions(df) == b.get_entry_conditions(df)).all()
    sig = np.flatnonzero((np.arange(N) % 3) == 0)
    for i in sig[:6]:
        assert tag_weight(a._st_tags[i]) == pytest.approx(w[i], abs=1e-4)
        assert a.custom_stake_amount("AAA/USDT", None, 1, 150.0, 1, 1e9, 1, a._st_tags[i], "long") == \
            pytest.approx(150 * w[i], rel=1e-3)


def test_empty_table_is_neutral(tmp_path):
    a = _arm(tmp_path)
    a.get_entry_conditions(pd.DataFrame({"date": DATES}))
    assert all(tag_weight(t) == 1.0 for t in a._st_tags if t)
    assert tag_weight("reversion:gbb") == 1.0


def test_bar_weights_are_stake_neutral_per_bar():
    from research.xsel.weights import bar_weights

    e = pd.DataFrame({"signal": pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 2 + ["2024-01-03"], utc=True)})
    w = bar_weights(e, np.array([0.9, 0.1, 0.5, 0.2, 0.8, 0.3]))
    assert w[:3].sum() == pytest.approx(3) and w[3:5].sum() == pytest.approx(2) and w[5] == 1.0
    assert w[0] > w[1] and w[2] == w[0] and w[4] > w[3]


@pytest.mark.skipif(not (STRAT / "NNNC" / "NNNC_XS_BAR.py").exists(), reason="arm classes not built yet")
def test_arms_share_w_frees_model_key():
    from evaluation.fingerprint import load_config, load_strategy_class
    from Framework import ModelKey as MK

    cfg = load_config(STRAT / "config" / "config_wf_b150w.json")
    tr = "20210101-20240624"

    def key(name):
        c = load_strategy_class(name)
        f = type(f"{name}_f06", (c,), {"MODEL_TRAIN_TIMERANGE": tr, "MODEL_SEED": 1, "__module__": c.__module__})
        return MK.key_hash(MK.resolve(f, cfg))

    k = key("NNNC_W_FREE")
    for n in ("NNNC_XS_NEUTRAL", "NNNC_XS_BAR", "NNNC_XS_SIZE", "NNNC_XS_PL01"):
        assert key(n) == k, n
