"""061: the score-sizer mixin (NNNC/_score_sizer.py) on a stub width book, and the arm classes' model keys."""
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

from _score_sizer import ScoreSizerMixin, strip_score  # noqa: E402

N = 400
DATES = pd.date_range("2024-01-01", periods=N, freq="15min", tz="UTC")


class _Book:
    """stub width book: entries on every 3rd row, tagged; stake passes through."""

    def get_entry_conditions(self, dataframe):
        m = (np.arange(len(dataframe)) % 3) == 0
        self._st_tags = np.where(m, "reversion:gbb", "").astype(object)
        return pd.Series(m, index=dataframe.index)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, *a, **kw):
        return proposed_stake


def _arm(tmp_path, source, scores=None, thr=0.5, **kw):
    path = ""
    if scores is not None:
        path = str(tmp_path / "s.feather")
        pd.DataFrame({"pair": "AAA/USDT", "date": DATES, "fold_id": "f00", "score": scores}).to_feather(path)
    cls = type("Arm", (ScoreSizerMixin, _Book), {"SCORE_SOURCE": source, "SCORE_TABLE": path,
                                                  "SCORE_THRESHOLDS": {"k": thr}, **kw})
    a = cls()
    a.MODEL_TRAIN_TIMERANGE, a.curr_pair = "k", "AAA/USDT"
    return a


def _frame():
    return pd.DataFrame({"date": DATES})


def _stake(a, tag):
    return a.custom_stake_amount("AAA/USDT", None, 1.0, 150.0, 10.0, 1e9, 1.0, tag, "long")


def test_entries_unchanged_and_tags(tmp_path):
    s = np.linspace(0, 1, N)
    s[3] = np.nan
    a, b = _arm(tmp_path, "table", s), _Book()
    df = _frame()
    assert (a.get_entry_conditions(df) == b.get_entry_conditions(df)).all()
    sig = (np.arange(N) % 3) == 0
    assert a._st_tags[3] == "reversion:gbb:na"
    hi = sig & (s >= 0.5)
    assert all(t.endswith(":hi") for t in a._st_tags[hi])
    assert all(strip_score(t) == "reversion:gbb" for t in a._st_tags[sig])


def test_capital_neutral_weights(tmp_path):
    a = _arm(tmp_path, "table", np.zeros(N))
    hi, lo, na = _stake(a, "reversion:gbb:hi"), _stake(a, "reversion:gbb:lo"), _stake(a, "reversion:gbb:na")
    assert hi == pytest.approx(200.0) and lo == pytest.approx(100.0) and na == pytest.approx(150.0)
    assert 0.5 * hi + 0.5 * lo == pytest.approx(150.0)


def test_neutral_weights_leave_stake(tmp_path):
    a = _arm(tmp_path, "table", np.zeros(N), SCORE_WEIGHTS=(1.0, 1.0))
    assert _stake(a, "reversion:gbb:hi") == _stake(a, "reversion:gbb:lo") == pytest.approx(150.0)


def test_placebo_day_blocks_and_determinism(tmp_path):
    a1, a2 = _arm(tmp_path, "placebo", SCORE_PLACEBO_SEED=611), _arm(tmp_path, "placebo", SCORE_PLACEBO_SEED=611)
    f1, f2 = a1.score_flag(_frame()), a2.score_flag(_frame())
    assert (f1 == f2).all()
    day = DATES.floor("D")
    assert all(len(set(f1[day == d])) == 1 for d in day.unique())          # constant within a day
    big = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=96 * 400, freq="15min", tz="UTC")})
    assert abs(a1.score_flag(big).mean() - 0.5) < 0.1


def test_unknown_fold_refuses(tmp_path):
    a = _arm(tmp_path, "table", np.zeros(N))
    a.MODEL_TRAIN_TIMERANGE = "other"
    with pytest.raises(KeyError):
        a.get_entry_conditions(_frame())


@pytest.mark.skipif(not (STRAT / "NNNC" / "NNNC_RS_XA.py").exists(), reason="arm classes not built yet")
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
    for n in ("NNNC_RS_NEUTRAL", "NNNC_RS_XA", "NNNC_RS_HAR", "NNNC_RS_PL01"):
        assert key(n) == k, n
