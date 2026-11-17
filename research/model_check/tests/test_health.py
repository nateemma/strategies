"""057 T029: training health: a constant predictor is COLLAPSED; unrecorded training history is 'unavailable';
calibration slope recovers a known slope."""
import numpy as np
from research.model_check.core.evaluate import evaluate
from research.model_check.core.stats import calibration_slope
from research.model_check.tests.conftest import permitted_scaler, replay_ok, spec, world


def test_unrecorded_training_history_is_unavailable_and_constant_collapses(prereg):
    table, train, folds = world("constant")
    r = evaluate(table, train, folds, spec(), prereg, provenance=permitted_scaler(folds), replay=replay_ok(folds),
                 label_agreement=1.0, training_records=None, draws=200)["heads"]["y"]
    h = r["training_health"]
    assert all(v["loss_gap"] == "unavailable" and v["stop_epoch"] == "unavailable" for v in h.values())
    assert all(v["collapsed"] for v in h.values())


def test_calibration_slope_known_answer():
    x = np.linspace(-1, 1, 1000)
    assert abs(calibration_slope(x, 0.5 * x + 0.1) - 0.5) < 1e-6
