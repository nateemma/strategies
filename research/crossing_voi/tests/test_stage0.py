"""047 T015: purge per h; a crossing fully determined by present-state features is predicted (BA ~ 1)."""
import numpy as np
import pandas as pd

from research.crossing_voi.stage0 import train_pool
from research.indicator_voi import stats as S
from research.indicator_voi.stage2 import fit_persistence


class _Rows:
    def __init__(self, n):
        self.date = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC").values
        self.cand = np.ones(n, bool)


def test_purge_by_h():
    r = _Rows(2000)
    ts = pd.Timestamp(r.date[1500]).tz_localize("UTC")
    for h in (4, 16, 48, 96):
        p = train_pool(r, ts, h, 0)
        assert (r.date[p] + np.timedelta64(15 * h, "m") < r.date[1500]).all()
        assert (r.date[p] + np.timedelta64(15 * h, "m") < r.date[1500]).sum() == len(p)


def test_mechanical_event_is_learnable():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 3)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.float32)
    p = fit_persistence(X[:4000], y[:4000], X[4000:])
    ba = S.balanced_accuracy(y[4000:], p > y[:4000].mean())
    assert ba > 0.95
