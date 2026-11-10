"""045 T013: stage-2 leakage guards and the stage-1 selection rule."""
import types

import numpy as np
import pandas as pd

from research.indicator_voi import common as C
from research.indicator_voi import stage1 as S1
from research.indicator_voi import stage2 as S2


def _rows(n=2000):
    r = types.SimpleNamespace()
    r.date = (pd.Timestamp("2023-01-01", tz="UTC") + pd.to_timedelta(np.arange(n) * 15, "min")).values
    r.cand = np.ones(n, bool)
    return r


def test_training_rows_end_a_horizon_before_test_start():
    r = _rows()
    start = pd.Timestamp("2023-01-10", tz="UTC")
    tr = S2.train_rows(r, start, 0)
    last = pd.Timestamp(r.date[tr].max(), tz="UTC")
    assert last + C.HORIZON * pd.Timedelta(minutes=15) < start
    assert last + (C.HORIZON + 1) * pd.Timedelta(minutes=15) >= start


def test_subsample_is_seeded_and_capped(monkeypatch):
    monkeypatch.setattr(C, "MAX_TRAIN", 100)
    r = _rows()
    a = S2.train_rows(r, pd.Timestamp("2023-02-01", tz="UTC"), 3)
    b = S2.train_rows(r, pd.Timestamp("2023-02-01", tz="UTC"), 3)
    assert len(a) == 100 and np.array_equal(a, b)


def test_persistence_scaler_uses_training_rows_only():
    rng = np.random.default_rng(0)
    Xtr = rng.normal(size=(500, 2))
    ytr = (Xtr[:, 0] > 0).astype(float)
    te = rng.normal(size=(10, 2))
    p1 = S2.fit_persistence(Xtr, ytr, te)
    p2 = S2.fit_persistence(Xtr, ytr, np.vstack([te, 1e6 * np.ones((5, 2))]))[:10]
    assert np.allclose(p1, p2)


def test_label_and_features():
    v = np.array([[0.0, 1.0], [1.0, 1.0], [3.0, np.nan]])
    assert S2.pfeat(v).tolist() == [[1.0, 1.0], [1.0, 0.0]]
    y = S2.label(v, 1.0)
    assert y[0] == 1.0 and np.isnan(y[1])


def test_selection_key_prefers_lower_of_two_ranks_then_gain():
    a = {"rank": {"late": 0.99, "E0": 0.95}, "gain": {"late": 1.0, "E0": 1.0}}
    b = {"rank": {"late": 0.97, "E0": 0.97}, "gain": {"late": 0.0, "E0": 0.0}}
    c = {"rank": {"late": 0.97, "E0": 0.97}, "gain": {"late": 2.0, "E0": 2.0}}
    order = sorted({"a": a, "b": b, "c": c}.items(), key=lambda kv: S1.select_key(*kv), reverse=True)
    assert [k for k, _ in order] == ["c", "b", "a"]
