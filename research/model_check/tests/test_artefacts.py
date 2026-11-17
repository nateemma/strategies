"""057 T009: Constitution XI 1.2.0 handling of fitted artefacts (FR-016, FR-016a)."""
import pandas as pd
from research.model_check.core.evaluate import evaluate
from research.model_check.core.instrument import artefacts
from research.model_check.tests.conftest import permitted_scaler, replay_ok, spec, world


def _fold():
    _, _, folds = world(pairs=1)
    return folds[1]


def test_shared_fixed_input_scaler_permitted_with_shift():
    f = _fold()
    a = artefacts(permitted_scaler([f])[f.key], f, 0.05)
    assert a["void_reasons"] == [] and not a["short_history"]
    assert a["artefacts"][0]["centre_shift_iqr"]["a"] == -0.01


def test_short_history_flag_above_threshold():
    f = _fold()
    p = permitted_scaler([f])[f.key]
    p[0]["fold_center"] = [0.2, 0.0]
    a = artefacts(p, f, 0.05)
    assert a["short_history"] and a["void_reasons"] == []


def test_fixed_scaler_without_fit_span_record_is_void():
    f = _fold()
    p = permitted_scaler([f])[f.key]
    p[0]["fit_span"] = None
    assert artefacts(p, f, 0.05)["void_reasons"]


def test_other_shared_artefact_voids_fold():
    f = _fold()
    p = [{"kind": "other", "file": "class_weights.pkl", "shared": True, "fit_span": {"fit_end": "2023-01-30"}}]
    assert artefacts(p, f, 0.05)["void_reasons"]


def test_other_artefact_fitted_over_test_window_voids_fold():
    f = _fold()
    end = str((f.test_start + pd.Timedelta(days=3)).date())
    p = [{"kind": "other", "file": "pca.pkl", "shared": False, "fit_span": {"fit_end": end}}]
    assert artefacts(p, f, 0.05)["void_reasons"]


def test_void_fold_excluded_and_named(prereg):
    table, train, folds = world("skilled")
    prov = permitted_scaler(folds)
    prov[folds[1].key] = [{"kind": "other", "file": "pca.pkl", "shared": True, "fit_span": {"fit_end": "2030-01-01"}}]
    r = evaluate(table, train, folds, spec(), prereg, provenance=prov, replay=replay_ok(folds), label_agreement=1.0,
                 draws=300)
    assert r["void_folds"] == [folds[1].key]
    assert folds[1].key not in r["heads"]["y"]["skill"]["folds"]
