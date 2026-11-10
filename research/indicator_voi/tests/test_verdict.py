"""045 T017: verdict precedence and the stage-3 rule."""
import numpy as np

from research.indicator_voi import stage3 as S3
from research.indicator_voi import stats as S
from research.indicator_voi import verdict as V

S1 = {"survivors": ["a", "b"], "top20": ["a", "c"]}


def test_instrument_failure_wins():
    assert V.decide({"ok": False}, S1, {"candidates": ["a"]})["verdict"] == "INSTRUMENT_FAILED"


def test_no_candidate_and_stop_stages():
    v = V.decide({"ok": True}, S1, {"candidates": []})
    assert v["verdict"] == "NO_CANDIDATE"
    assert v["stopped_at"] == {"a": "S3", "b": "S3", "c": "S1"}


def test_candidates():
    v = V.decide({"ok": True}, S1, {"candidates": ["b"]})
    assert v["verdict"] == "CANDIDATES" and v["candidates"] == ["b"] and v["stopped_at"]["b"] == "CANDIDATE"


def _trades(n=300):
    era = np.array(["E0"] * n + ["early"] * n + ["late"] * n)
    rng = np.random.default_rng(3)
    net = rng.normal(0, 10, 3 * n)
    return net, era


def test_stage3_needs_every_era_positive():
    net, era = _trades()
    u = S.shift_u(200)
    good = (net > 0).astype(np.int8)
    assert S3.score(net, era, good, 1, u)["pass"]
    bad = good.copy()
    bad[era == "early"] = 1 - bad[era == "early"]      # wrong way in one era
    assert not S3.score(net, era, bad, 1, u)["pass"]


def test_stage3_unpredicted_trades_are_ignored():
    net, era = _trades()
    bh = (net > 0).astype(np.int8)
    bh[::3] = -1
    r = S3.score(net, era, bh, 1, S.shift_u(50))
    assert r["n"]["E0"] == 200
