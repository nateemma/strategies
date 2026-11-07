"""Verification's tests of agreement (042 FR-018, FR-020, FR-030)."""
from __future__ import annotations

import json
import subprocess

import pytest

from research.rules_sandbox import verify as V

TOL = {"trade_match_min": 0.98, "wallet_pp_max": 0.5, "gain_abs_pp": 1.0, "gain_rel": 0.25, "sign_above_pp": 1.0}


def test_gain_test_uses_the_larger_limit():
    assert V.gain_test(1.9, 1.0, TOL)["pass"]  # within 1 pp
    assert not V.gain_test(2.1, 1.0, TOL)["pass"]
    assert V.gain_test(12.4, 10.0, TOL)["pass"]  # within 25%
    assert not V.gain_test(12.6, 10.0, TOL)["pass"]


def test_gain_test_catches_a_replay_twice_the_real_gain():
    assert not V.gain_test(10.0, 5.0, TOL)["pass"]
    assert not V.gain_test(-17.3, -8.65, TOL)["pass"]


def test_sign_test_applies_only_above_one_pp():
    assert V.gain_test(-0.3, 0.3, TOL)["pass"]
    t = V.gain_test(-0.5, 1.2, TOL)
    assert t["within"] is False or t["sign_ok"] is False
    assert V.gain_test(-0.1, 0.9, TOL)["pass"] is True  # both under 1 pp, error within 1 pp


def _side(wallet_replay=1.0, wallet_real=1.0, union=100, matched=100, folds=("f00", "f08")):
    return {f: {"union": union, "matched": matched, "wallet_replay": wallet_replay, "wallet_real": wallet_real, "causes": {}} for f in folds}


ROW = {"class": "cap", "arm": "a", "control": "c"}
EARLY, LATE = ["f00"], ["f08"]


def test_any_miss_on_either_side_fails_the_row():
    assert V.row_result(ROW, _side(), _side(), TOL, EARLY, LATE)["pass"]
    assert not V.row_result(ROW, _side(matched=90), _side(), TOL, EARLY, LATE)["pass"]
    assert not V.row_result(ROW, _side(), _side(matched=90), TOL, EARLY, LATE)["pass"]
    assert not V.row_result(ROW, _side(wallet_replay=1.6), _side(), TOL, EARLY, LATE)["pass"]


def test_summed_window_for_the_2022_row():
    r = V.row_result({**ROW, "window": "summed"}, _side(), _side(), TOL, EARLY, LATE)
    assert set(r["gain_tests"]) == {"all"}


def test_summed_2022_row_counts_toward_the_rating():
    good = V.row_result(ROW, _side(), _side(), TOL, EARLY, LATE)
    bad = V.row_result({**ROW, "window": "summed"}, _side(wallet_replay=3.0, wallet_real=0.0), _side(), TOL, EARLY, LATE)
    assert V.rate_classes([good, bad])["cap"]["rating"] == "UNVERIFIED"


def test_rating_and_gain_error():
    good = V.row_result(ROW, _side(), _side(), TOL, EARLY, LATE)
    assert V.rate_classes([good]) == {"cap": {"rating": "VERIFIED", "gain_error_pp": 0.0, "rows": 1, "misses": []}}


def test_an_explained_miss_does_not_pass():
    arm = _side(matched=90)
    arm["f00"]["causes"] = {"wallet contention": {"n": 10, "pp": 0.1}}
    r = V.row_result(ROW, arm, _side(), TOL, EARLY, LATE)
    assert not r["pass"] and V.rate_classes([r])["cap"]["rating"] == "UNVERIFIED"


def test_refuses_an_uncommitted_preregistration(tmp_path, monkeypatch):
    git = ["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "start"], check=True)
    monkeypatch.setattr(V, "STRAT", tmp_path)
    p = tmp_path / "prereg.json"
    p.write_text(json.dumps({}))
    with pytest.raises(V.Refused, match="not committed"):
        V.frozen_check(p)
    subprocess.run([*git, "add", "prereg.json"], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    V.frozen_check(p)
    p.write_text(json.dumps({"changed": 1}))
    with pytest.raises(V.Refused, match="uncommitted"):
        V.frozen_check(p)
