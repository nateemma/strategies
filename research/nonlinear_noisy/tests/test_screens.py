"""049 T014: frontier crossing counting, quantity median bit, verdict precedence."""
import numpy as np

from research.nonlinear_noisy.frontier import crossings, interp_false, score_crossings
from research.nonlinear_noisy.quantities import median_bit
from research.nonlinear_noisy.verdict import decide


def test_crossings_and_false_and_lag():
    g = np.array([-1, 1, 1, -1, -1, -1] + [-1] * 20 + [1] * 5, float)
    idx, d = crossings(g)
    assert idx.tolist() == [1, 3, 26] and d.tolist() == [1, -1, 1]
    lags, false, total = score_crossings(idx, d, np.array([0, 25]), np.array([1, 1]), np.ones(len(g), bool))
    assert total == 3 and false == 1                    # 1 -> 3 reverses within 16 bars
    assert sorted(lags) == [1, 1]                       # up at 1 vs ref 0; up at 26 vs ref 25; down unmatched


def test_interp_false_needs_lag_in_range():
    curve = [{"lag_median": 2.0, "false_rate": 0.4}, {"lag_median": 6.0, "false_rate": 0.2}]
    assert abs(interp_false(curve, 4.0) - 0.3) < 1e-12
    assert interp_false(curve, 8.0) is None


def test_median_bit_ignores_nan():
    b = median_bit(np.array([1.0, 2.0, np.nan, 3.0, 4.0]))
    assert b.tolist() == [0, 0, -1, 1, 1]


def test_verdict():
    assert decide({}, {}, {"instrument_ok": False}, {})["verdict"] == "INSTRUMENT_FAILED"
    v = decide({}, {"claim2_holds": False}, {"instrument_ok": True, "passed": ["kf_nis_ema16"]}, {"candidates": []})
    assert v["verdict"] == "CANDIDATES" and v["candidates"] == [{"name": "kf_nis_ema16", "label": "SIZER"}]
    assert decide({}, {}, {"instrument_ok": True, "passed": []}, {"candidates": []})["verdict"] == "NO_CANDIDATE"
