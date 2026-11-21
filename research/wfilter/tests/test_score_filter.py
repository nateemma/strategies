"""060: the score-filter mixin (NNNC/_score_filter.py) on a stub width book, and the arm classes' model keys."""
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

from _score_filter import ScoreFilterMixin  # noqa: E402

N = 400
DATES = pd.date_range("2024-01-01", periods=N, freq="15min", tz="UTC")


class _Book:
    """stub width book: entries on every 3rd row, tagged."""

    def get_entry_conditions(self, dataframe):
        m = (np.arange(len(dataframe)) % 3) == 0
        self._st_tags = np.where(m, "reversion:gbb", "").astype(object)
        return pd.Series(m, index=dataframe.index)


def _arm(tmp_path, source, scores=None, thr=0.5, **kw):
    path = ""
    if scores is not None:
        path = str(tmp_path / "s.feather")
        pd.DataFrame({"pair": "AAA/USDT", "date": DATES, "fold_id": "f00", "score": scores}).to_feather(path)
    cls = type("Arm", (ScoreFilterMixin, _Book), {"SCORE_SOURCE": source, "SCORE_TABLE": path,
                                                   "SCORE_THRESHOLDS": {"k": thr}, **kw})
    a = cls()
    a.MODEL_TRAIN_TIMERANGE, a.curr_pair = "k", "AAA/USDT"
    return a


def _frame():
    return pd.DataFrame({"date": DATES})


def test_none_is_the_unfiltered_book(tmp_path):
    a, b = _arm(tmp_path, "none"), _Book()
    df = _frame()
    assert (a.get_entry_conditions(df) == b.get_entry_conditions(df)).all()
    assert (a._st_tags == b._st_tags).all()


def test_table_vetoes_below_threshold_and_keeps_missing(tmp_path):
    s = np.linspace(0, 1, N)
    s[3] = np.nan                                            # a signal row with no score is kept
    a = _arm(tmp_path, "table", s, thr=0.5)
    m = a.get_entry_conditions(_frame()).to_numpy()
    sig = (np.arange(N) % 3) == 0
    want = sig & ~(s < 0.5)
    assert (m == want).all() and m[3]
    assert (a._st_tags[sig & ~want] == "").all()              # vetoed rows lose their tag
    assert (a._st_tags[want] == "reversion:gbb").all()


def test_placebo_share_and_determinism(tmp_path):
    a1, a2 = _arm(tmp_path, "placebo", SCORE_PLACEBO_SEED=601), _arm(tmp_path, "placebo", SCORE_PLACEBO_SEED=601)
    k1, k2 = a1.score_keep(_frame()), a2.score_keep(_frame())
    assert (k1 == k2).all() and abs(k1.mean() - 0.5) < 0.08
    assert (k1 != _arm(tmp_path, "placebo", SCORE_PLACEBO_SEED=602).score_keep(_frame())).any()


def test_unknown_fold_refuses(tmp_path):
    a = _arm(tmp_path, "table", np.zeros(N))
    a.MODEL_TRAIN_TIMERANGE = "other"
    with pytest.raises(KeyError):
        a.get_entry_conditions(_frame())


@pytest.mark.skipif(not (STRAT / "NNNC" / "NNNC_WF_XA.py").exists(), reason="arm classes not built yet")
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
    for n in ("NNNC_WF_NEUTRAL", "NNNC_WF_XA", "NNNC_WF_HAR", "NNNC_WF_PL01"):
        assert key(n) == k, n
