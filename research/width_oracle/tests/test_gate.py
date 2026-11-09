"""044 T019: the gate rule on fixture cells."""
import pytest

from research.width_oracle import gate as G


def _cells(perf, off=(-100.0, -100.0, -100.0), trades=50):
    def arm(nets):
        return {"missing_windows": [], "eras": {e: {"n_trades": trades, "net5": n, "net5_per_trade": n / trades if trades else None}
                                               for e, n in zip(("E0", "early", "late"), nets)}}
    return {"off": arm(off), "perfect": arm(perf)}


CENSUS = {"per_era": {e: {"n_candidates": 1000} for e in ("E0", "early", "late")}}


def test_all_eras_pass():
    assert G.decide(_cells((10.0, 20.0, 30.0)), CENSUS)["gate"] == "PASS"


@pytest.mark.parametrize("perf", [(10.0, 20.0, -5.0), (10.0, -150.0, 30.0)])
def test_one_era_fails_the_gate(perf):
    assert G.decide(_cells(perf), CENSUS)["gate"] == "FAIL"


def test_positive_but_below_off_fails():
    assert G.decide(_cells((10.0, 20.0, 30.0), off=(5.0, 50.0, 5.0)), CENSUS)["gate"] == "FAIL"


def test_few_candidates_or_zero_trades_is_inconclusive():
    small = {"per_era": {**CENSUS["per_era"], "E0": {"n_candidates": 120}}}
    assert G.decide(_cells((10.0, 20.0, 30.0)), small)["gate"] == "INCONCLUSIVE"
    assert G.decide(_cells((10.0, 20.0, 30.0), trades=0), CENSUS)["gate"] == "INCONCLUSIVE"


def test_fail_outranks_inconclusive():
    small = {"per_era": {**CENSUS["per_era"], "E0": {"n_candidates": 120}}}
    assert G.decide(_cells((10.0, 20.0, -30.0)), small)["gate"] == "FAIL"


def test_missing_window_or_failed_liveness_refuses():
    c = _cells((10.0, 20.0, 30.0))
    c["perfect"]["missing_windows"] = ["f03"]
    assert G.refusals(c, {"liveness": {"ok": True}})
    assert G.refusals(_cells((1.0, 1.0, 1.0)), {"liveness": {"ok": False}})
    assert G.refusals(_cells((1.0, 1.0, 1.0)), {})
    assert not G.refusals(_cells((1.0, 1.0, 1.0)), {"liveness": {"ok": True}})
