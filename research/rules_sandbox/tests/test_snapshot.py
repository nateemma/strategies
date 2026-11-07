"""Book snapshots hold what each arm RAN, not today's class (042 research R5)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

BOOKS = Path(__file__).resolve().parents[1] / "books"


def _b(name):
    return json.loads((BOOKS / f"{name}.json").read_text())


def _fold(name):
    return _b(name)["folds"]["f00"]


def test_grace_comes_from_the_arms_own_record():
    assert _fold("wf_aro_a029")["exit_params"]["stoploss_grace_hours"] == 6.5
    assert _fold("wf_aro_g24")["exit_params"]["stoploss_grace_hours"] == 24.0


def test_held_add_comes_from_the_record():
    assert _b("cs_aro_hp")["held_add"]["in_profit_only"] is True
    assert _b("cs_aro")["held_add"] is None


def test_atr_take_profit_arm():
    assert _fold("sw_aro_c2")["exit_params"]["take_profit_atr_mult"] == pytest.approx(2.897, abs=1e-3)
    assert _fold("wf_aro_a029")["exit_params"]["take_profit_atr_mult"] is None


def test_gate_arm_and_its_control_share_a_startup():
    assert _b("sw_aro_gate")["startup_candle_count"] == _b("sw_aro_gateoff")["startup_candle_count"] == 4096


def test_entry_score_declared_per_model():
    assert _b("cs_aro")["entry_score"] == "p_buy"
    assert _b("mt2b")["entry_score"] == "p_trading_trade"


def test_params_sha_matches_the_plan():
    strat = BOOKS.parents[2]
    for name in ("cs_aro", "wf_aro_a029", "sw_aro_gate"):
        plan = json.loads((strat / "evaluation" / "folds" / f"plan_{name}.json").read_text())
        assert _b(name)["params_sha"] == plan["params_sha"]
