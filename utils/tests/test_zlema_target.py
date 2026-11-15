"""056: the ZLEMA-target labels (NNPredict/_zlema_target.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "NNPredict"))
from _zlema_target import ZlemaTargetMixin  # noqa: E402
from utils.TrendOracleSignals import zlema  # noqa: E402


class _S(ZlemaTargetMixin):
    target_max_gain = target_max_loss = 8.0
    atr_floor = 1e-3


def _df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    return pd.DataFrame({"close": c, "atr_pct": np.full(n, 0.004)})


def test_raw_span_is_point_return_at_h():
    s, d = _S(), _df()
    s.TARGET_ZLEMA_SPAN, s.TARGET_H = 0, 16
    y = s.get_training_labels(d.copy())
    c = d["close"].to_numpy()
    want = np.clip((c[16:] - c[:-16]) / c[:-16] / 0.004, -8, 8) / 8
    assert np.allclose(y[:-16], want, atol=1e-6) and (y[-16:] == 0).all()


def test_zlema_span_uses_the_smoothed_series():
    s, d = _S(), _df()
    s.TARGET_ZLEMA_SPAN, s.TARGET_H = 24, 16
    y = s.get_training_labels(d.copy())
    z = zlema(d["close"], 24).to_numpy()
    want = np.clip((z[16:] - z[:-16]) / z[:-16] / 0.004, -8, 8) / 8
    ok = np.isfinite(want)
    assert ok.sum() > 300 and np.allclose(y[:-16][ok], want[ok], atol=1e-6) and (y[:-16][~ok] == 0).all()


def test_label_at_t_is_unchanged_by_data_after_t_plus_h():
    s, d = _S(), _df()
    s.TARGET_ZLEMA_SPAN, s.TARGET_H = 12, 16
    full = s.get_training_labels(d.copy())
    cut = s.get_training_labels(d.iloc[:300].copy())
    assert np.allclose(full[:300 - 16], cut[:300 - 16], atol=0)
