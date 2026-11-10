"""046 T012: verdict precedence."""
from research.burst_sizer.judge import decide


def _j(verdict="PASS", paired="IMPROVED", delta=8.0, early=4.0, late=3.0):
    return {"verdict": verdict, "failed": [], "paired": {"verdict": paired, "delta_pp": delta},
            "early_gain_pp": early, "late_gain_pp": late}


PL = _j(paired="UNCHANGED", delta=0.5)


def test_instrument_failure_wins():
    assert decide(False, _j(), PL, 1.0)["verdict"] == "INSTRUMENT_FAILED"


def test_pass():
    assert decide(True, _j(), PL, 0.0)["verdict"] == "PASS"


def test_needs_improved():
    assert decide(True, _j(paired="UNCHANGED"), PL, 1.0)["verdict"] == "FAIL"


def test_placebo_must_lose():
    assert decide(True, _j(delta=2.0), _j(delta=2.5), 1.0)["verdict"] == "FAIL"


def test_e0_negative_fails():
    assert decide(True, _j(), PL, -0.1)["verdict"] == "FAIL"
    assert decide(True, _j(), PL, None)["verdict"] == "FAIL"


def test_small_margin_inconclusive():
    assert decide(True, _j(late=0.8), PL, 1.0)["verdict"] == "INCONCLUSIVE"


def test_judge_fail_and_inconclusive():
    assert decide(True, _j(verdict="FAIL"), PL, 1.0)["verdict"] == "FAIL"
    assert decide(True, _j(verdict="INCONCLUSIVE"), PL, 1.0)["verdict"] == "INCONCLUSIVE"
