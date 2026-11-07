"""The pass test and the log (042 FR-016, FR-031, FR-032)."""
from __future__ import annotations

from research.rules_sandbox import screen as S

GOOD = {1: {"early": 3.0, "late": 2.0}, 2: {"early": 4.0, "late": 2.5}}


def _d(verdicts=None, n=2, rating="VERIFIED", err=0.5, gains=GOOD, inert=False):
    return S.decide(verdicts if verdicts is not None else {1: "PASS", 2: "PASS"}, n, rating, err, gains, inert)[0]


def test_pass_needs_every_seed():
    assert _d() == "PASS"
    assert _d({1: "PASS", 2: "FAIL"}) == "FAIL"


def test_a_single_seed_cannot_pass():
    assert _d({1: "PASS"}, n=1) == "CANNOT_PASS_SEEDS"


def test_inconclusive_and_missing_never_pass():
    assert _d({1: "PASS", 2: "INCONCLUSIVE"}) == "INCONCLUSIVE"
    assert _d({1: "PASS", 2: "MISSING"}) == "MISSING"


def test_inert_is_reported_as_inert_not_as_a_null_finding():
    assert _d(inert=True) == "INERT"


def test_unverified_class_must_beat_its_gain_error_in_both_halves():
    assert _d(rating="UNVERIFIED", err=1.0) == "PASS"
    assert _d(rating="UNVERIFIED", err=2.2) == "FAIL"


def test_unverified_with_unknown_error_cannot_pass():
    assert _d(rating="UNVERIFIED", err=None) == "FAIL"


def test_log_is_append_only_and_counts_rules(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    a = S.append_log({"rule": "a", "params": {}, "book": "b", "outcome": "FAIL"}, log)
    b = S.append_log({"rule": "b", "params": {}, "book": "b", "outcome": "CANNOT_PASS_SEEDS"}, log)
    first = log.read_text().splitlines()[0]
    assert (a["id"], b["id"]) == (1, 2)
    assert S.rules_tried(log) == 2
    near = S.mark_near_miss(1, log)
    assert near["near_miss_of"] == 1 and near["near_miss_sent"] is True
    assert log.read_text().splitlines()[0] == first and len(log.read_text().splitlines()) == 3
    assert S.rules_tried(log) == 2  # a near-miss decision is not another rule tried
