"""047 T018: forecast-split pass rule, labelling precedence, break-even on a flipped bit."""
import numpy as np

from research.crossing_voi.stage2 import breakeven_curve
from research.crossing_voi.verdict import decide
from research.indicator_voi import stats as S
from research.indicator_voi.stage3 import score


def test_split_rule_needs_every_era():
    rng = np.random.default_rng(0)
    n = 900
    era = np.array(["early"] * 300 + ["late"] * 300 + ["E0"] * 300)
    bit = (rng.random(n) < 0.5).astype(np.int8)
    net = rng.normal(size=n) + 2.0 * bit * (era != "E0")
    r = score(net, era, bit, 1, S.shift_u(200, seed=3))
    assert not r["pass"] and r["gain"]["late"] > r["null_p95"]["late"]


def test_label_precedence_and_verdict():
    s1 = {"top20": ["a|up|16"], "rows": {"a|up|16": {"pass": True}}}
    s2 = {"rows": {"a|up|16": {"label": "MECHANICAL", "reference": False},
                   "ctl_bbmid|up|16": {"label": "MECHANICAL", "reference": True}}}
    v = decide(True, s1, s2)
    assert v["verdict"] == "CANDIDATES" and v["candidates"] == [{"event": "a|up|16", "label": "MECHANICAL"}]
    assert v["stopped_at"]["a|up|16"] == "candidate"
    assert decide(False, s1, s2)["verdict"] == "INSTRUMENT_FAILED"


def test_breakeven_on_flipped_bit():
    rng = np.random.default_rng(1)
    n = 1500
    era = np.array(["early"] * 500 + ["late"] * 500 + ["E0"] * 500)
    truth = (rng.random(n) < 0.5).astype(np.int8)
    net = rng.normal(size=n) + 1.0 * truth
    import research.crossing_voi.common as C
    C.BREAKEVEN_SEEDS = 20
    r = breakeven_curve(truth, net, era, 1, S.shift_u(200, seed=4))
    assert r["curve"][0]["ba"] == 1.0 and r["breakeven_ba"] is not None and 0.5 < r["breakeven_ba"] < 1.0
