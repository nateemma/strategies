"""043 T008 -- run_folds' no-model preflight admits a declared leak-oracle arm, and only that.

A class carrying LEAK_SIGNAL (LeakOracleMixin) is deliberately non-causal. It is admitted without
the trigger causality check, loudly, and the run record is stamped with its oracle config. A
model-free class with neither a trigger nor LEAK_SIGNAL is still refused exactly as before.
"""
from __future__ import annotations

import json
import types

import pytest
from evaluation import foldplan, run_folds
from evaluation.tests.test_run_folds_nomodel import SRC, _run, _write_plan, harness  # noqa: F401


def _cls(monkeypatch, **attrs):
    cls = types.SimpleNamespace(strategy_config=types.SimpleNamespace(needs_training=False), **attrs)
    monkeypatch.setattr(run_folds, "_load_strategy_class", lambda name: cls)
    return cls


def _plan():
    return foldplan.derive(json.loads(SRC.read_text()), "SimpleStrategies", "Ichimoku_LO_x", "lo_x",
                           run_id="lo_x_test")


def test_leak_oracle_arm_is_admitted_without_trigger_check(harness, monkeypatch, capsys):
    calls, tmp = harness
    _cls(monkeypatch, LEAK_SIGNAL="ichimoku_chikou", LEAK_ORACLE={"mode": "flip", "p": 0.3, "seed": 1})

    def boom(name):
        raise AssertionError("trigger check must not run for a leak-oracle arm")

    monkeypatch.setattr(run_folds, "_trigger_runnable", boom)
    assert _run(monkeypatch, _write_plan(tmp, _plan())) == 0
    assert "LEAK ORACLE ARM" in capsys.readouterr().out
    assert len(calls.evaluate) == 15
    rec = json.loads((tmp / "evaluation/folds/results_lo_x_test_seed1.json").read_text())
    assert rec["oracle_arm"] == {"mode": "flip", "p": 0.3, "seed": 1}


def test_untriggered_model_free_class_is_still_refused(harness, monkeypatch, capsys):
    calls, tmp = harness
    _cls(monkeypatch, TRIGGER_NAME=None)
    monkeypatch.setattr(run_folds, "_trigger_runnable", run_folds._trigger_runnable)
    assert _run(monkeypatch, _write_plan(tmp, _plan())) != 0
    assert "no TRIGGER_NAME" in capsys.readouterr().out
    assert calls.evaluate == []


def test_ordinary_trigger_arm_has_no_oracle_stamp(harness, monkeypatch):
    calls, tmp = harness
    _cls(monkeypatch, TRIGGER_NAME="gbb")
    monkeypatch.setattr(run_folds, "_trigger_runnable", lambda name: (True, "PASS"))
    assert _run(monkeypatch, _write_plan(tmp, _plan())) == 0
    rec = json.loads((tmp / "evaluation/folds/results_lo_x_test_seed1.json").read_text())
    assert "oracle_arm" not in rec
