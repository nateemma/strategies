"""044 T029: verdict on gate outcomes."""
import pytest

from research.width_oracle import verdict as V


def test_failed_gate_is_no_ceiling():
    assert V.decide({"gate": "FAIL"}) == "DONT_BUILD_NO_CEILING"


def test_inconclusive_gate_is_inconclusive():
    assert V.decide({"gate": "INCONCLUSIVE"}) == "INCONCLUSIVE"


def test_passed_gate_refuses_until_the_ladder_exists():
    with pytest.raises(SystemExit):
        V.decide({"gate": "PASS"})
