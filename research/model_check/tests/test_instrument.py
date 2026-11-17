"""057 T008: the instrument detects skill, reports its absence and refuses when broken (FR-012, FR-013, FR-017)."""
import numpy as np
from research.model_check.core.evaluate import evaluate
from research.model_check.core.store import dumps
from research.model_check.tests.conftest import permitted_scaler, replay_ok, spec, world


def _run(pred, prereg, table_fn=None):
    table, train, folds = world(pred)
    if table_fn:
        table = table_fn(table)
    return evaluate(table, train, folds, spec(), prereg, provenance=permitted_scaler(folds), replay=replay_ok(folds),
                    label_agreement=1.0, draws=500)


def test_skilled_model_passes_and_positive_control_above_chance(prereg):
    r = _run("skilled", prereg)["heads"]["y"]
    assert r["instrument"]["positive_control_above_chance"] == {"early": True, "late": True}
    assert r["instrument"]["null_at_chance"] == {"early": True, "late": True}
    assert r["verdict"]["verdict"] == "MODEL_PASS", r["verdict"]


def test_noise_model_fails_with_null_at_chance(prereg):
    r = _run("noise", prereg)["heads"]["y"]
    assert r["instrument"]["null_at_chance"] == {"early": True, "late": True}
    assert r["verdict"]["verdict"] == "MODEL_FAIL"
    assert not r["verdict"]["conditions"]["early_ci_above_chance"]


def test_labels_shifted_by_one_fold_refuse(prereg):
    """a broken scorer: the own target is misaligned (shifted by one fold), so the positive control, built from it,
    no longer tracks the realised return -> REFUSED_INSTRUMENT naming the failed check."""
    def shift(t):
        t = t.copy()
        t["target__y"] = np.roll(t["target__y"].to_numpy(), len(t) // 5)
        return t

    r = _run("skilled", prereg, shift)["heads"]["y"]
    assert r["verdict"]["verdict"] == "REFUSED_INSTRUMENT"
    assert any(x.startswith("positive_control_above_chance") for x in r["verdict"]["instrument_failures"])


def test_label_disagreement_refuses(prereg):
    table, train, folds = world("skilled")
    r = evaluate(table, train, folds, spec(), prereg, provenance=permitted_scaler(folds), replay=replay_ok(folds),
                 label_agreement=0.97, draws=300)["heads"]["y"]
    assert r["verdict"]["verdict"] == "REFUSED_INSTRUMENT" and "label_agreement" in r["verdict"]["instrument_failures"]


def test_collapsed_model_flagged(prereg):
    r = _run("constant", prereg)["heads"]["y"]
    assert r["instrument"]["collapsed_folds"] and r["verdict"]["verdict"] == "MODEL_FAIL"


def test_report_is_deterministic(prereg):
    assert dumps(_run("skilled", prereg)) == dumps(_run("skilled", prereg))


def test_null_catches_a_pipeline_that_does_not_permute(prereg, monkeypatch):
    """liveness of the liveness check: if the null's permutation were a no-op (a broken pipeline), the null equals
    the model, scores far from chance, and the card is refused."""
    from research.model_check.core import baselines as B

    monkeypatch.setattr(B, "day_permute", lambda y, dates, rng: y)
    r = _run("skilled", prereg)["heads"]["y"]
    assert r["verdict"]["verdict"] == "REFUSED_INSTRUMENT"
    assert "null_at_chance[early]" in r["verdict"]["instrument_failures"]


def test_missing_judged_era_is_incomplete_not_refused(prereg):
    table, train, folds = world("skilled")
    table = table[table["era"] != "early"]
    r = evaluate(table, train, folds, spec(), prereg, provenance=permitted_scaler(folds), replay=replay_ok(folds),
                 label_agreement=1.0, draws=300)["heads"]["y"]
    assert r["verdict"]["verdict"] == "INCOMPLETE" and r["verdict"]["instrument_failures"] == []
