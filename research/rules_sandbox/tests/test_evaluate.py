"""The evaluators run on sandbox records with unchanged logic, and their paths are always restored (042 FR-011)."""
from __future__ import annotations

import json

import pytest

from evaluation import bootstrap, halves, pool, risk
from research.nnnc_switches import judge
from research.rules_sandbox import books as B
from research.rules_sandbox import records as REC
from research.rules_sandbox.evaluate import sandbox_root
from research.rules_sandbox.screen import RULE_FILE


def _folds(cfg):
    return {f"f{i:02d}": cfg for i in range(15)}


def _write(root, tag, res, book):
    cfg = book["folds"]["f00"]
    for f in _folds(cfg):
        REC.write(root, tag, f, res)
    REC.write_plan(root, tag, _folds(cfg))


def test_paths_are_restored_even_on_an_exception(tmp_path):
    saved = (judge.STRAT, pool.ARMS, bootstrap.BT_RESULTS)
    with pytest.raises(RuntimeError), sandbox_root(tmp_path):
        assert pool.ARMS == tmp_path / "regime" / "arms" and judge.STRAT == tmp_path
        raise RuntimeError
    assert (judge.STRAT, pool.ARMS, bootstrap.BT_RESULTS) == saved


def test_evaluators_run_on_sandbox_records(tmp_path, fixture_cache, book_g24):
    ctl, _ = B.replay_fold(book_g24, "f00")
    arm, _ = B.replay_fold(book_g24, "f00", [{"name": "grace", "params": {"hours": 6.5}}])
    assert ctl.trades and REC.trades_hash(ctl.trades) != REC.trades_hash(arm.trades)
    _write(tmp_path, "sbx_ctl", ctl, book_g24)
    _write(tmp_path, "sbx_arm", arm, book_g24)
    pr = json.loads(RULE_FILE.read_text())
    pr["min_control_trades"] = 1
    with sandbox_root(tmp_path):
        v = judge.judge_one(pr, "sbx_arm", "sbx_ctl")
        a = pool.pool(json.loads((tmp_path / "evaluation/folds/plan_sbx_arm.json").read_text()))
        c = pool.pool(json.loads((tmp_path / "evaluation/folds/plan_sbx_ctl.json").read_text()))
        hs = halves.split(a, c)
        rk = risk.compare(a["trades"], c["trades"])
    assert v["verdict"] in ("PASS", "FAIL", "INCONCLUSIVE") and v["arm_trades"] == 15 * len(arm.trades)
    assert v["folds_changed"] == 15
    assert {"early", "late"} <= set(hs) and "verdict_sharpe" in rk
