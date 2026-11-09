import numpy as np
import pandas as pd

from research.leak_oracle import calibrate as CAL


def _df(n=40_000, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.02, n)
    pairs = np.where(rng.random(n) < 0.5, "A/USDT", "B/USDT")
    dates = pd.date_range("2023-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"pair": pairs, "date": dates, "r": r, "bit": (r > 0).astype(np.int8),
                         "sigma": np.full(n, 0.02), "window": "f00"})


def test_bisection_hits_targets_and_k_is_monotone():
    res = CAL.calibrate(_df(), [0.55, 0.70, 0.90])
    ks = [res["levels"][t]["k"] for t in ("0.55", "0.70", "0.90")]
    assert ks[0] > ks[1] > ks[2] > 0
    for t in ("0.55", "0.70", "0.90"):
        assert abs(res["levels"][t]["achieved_BA"] - float(t)) <= CAL.TOL


def test_balanced_accuracy_basic():
    assert CAL.balanced_accuracy([1, 1, 0, 0], [1, 0, 0, 0]) == 0.75
    assert np.isnan(CAL.balanced_accuracy([1, 1], [1, 0]))
