"""059 T016 / T017: degraded-oracle calibration, entries, break-even interpolation; Holm and the verdict rule."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from research.fld import oracle as O
from research.fld import verdict as V


def test_degraded_score_hits_its_target_auc():
    rng = np.random.default_rng(0)
    y = (rng.random(50000) < 0.2).astype(float)
    for a in (0.52, 0.6, 0.7, 0.9):
        assert abs(roc_auc_score(y, O.degraded(y, a, rng)) - a) < 0.005
    assert roc_auc_score(y, O.degraded(y, 1.0, rng)) > 0.999


def test_entries_are_top_q_and_non_overlapping():
    s = np.r_[np.zeros(10), 5, 6, 0, 0, 7, np.zeros(20), 9]
    e = O.entries(s, q=4 / len(s), h=3)
    assert list(e) == [10, 14, 35]               # 11 is inside 10's holding window


def test_break_even_interpolation_and_edge_cases():
    lv = np.array([0.5, 0.6, 0.7])
    assert abs(O.break_even(lv, [-10, -5, 5]) - 0.65) < 1e-9
    assert O.break_even(lv, [1, 2, 3]) == 0.5                 # random already pays
    assert np.isnan(O.break_even(lv, [-3, -2, -1]))           # never pays


def test_holm():
    adj = V.holm([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.2])


def test_cell_status_precedence():
    assert V.cell_status({"status": "not_covered"}, None) == "not_covered"
    assert V.cell_status({"status": "ok"}, None) == "incomplete"
    assert V.cell_status({"status": "ok"}, {"status": "no_ceiling"}) == "no_ceiling"
    assert V.cell_status({"status": "ok"}, {"status": "insufficient_events"}) == "insufficient_events"
    assert V.cell_status({"status": "ok"}, {"status": "ok"}) is None


def test_direction_score_hits_its_target_buy_vs_sell_auc():
    rng = np.random.default_rng(1)
    y3 = rng.choice([0, 1, 2], size=60000, p=[0.2, 0.6, 0.2])
    sig = y3 != 1
    for a in (0.55, 0.65, 0.8):
        s = O.degraded3(y3, a, rng)
        assert abs(roc_auc_score(y3[sig] == 2, s[sig]) - a) < 0.006
    s = O.degraded3(y3, 0.5, rng)                 # hold bars carry no information
    assert abs(roc_auc_score(y3 == 1, s) - 0.5) < 0.01


def test_exact_keep_rates():
    y = (np.random.default_rng(2).random(400) < 0.3).astype(float)
    assert np.allclose(O.keep_rates(y, 0.5), 0.5)                      # random score: no information
    for a in (0.6, 0.8, 1.0):
        k = O.keep_rates(y, a)
        assert abs(k.mean() - 0.5) < 1e-6 and k[y > 0].mean() > k[y == 0].mean()
    rng = np.random.default_rng(3)                                       # matches simulation
    sim = np.mean([(lambda s: s >= np.median(s))(O.degraded(y, 0.7, rng)) for _ in range(4000)], axis=0)
    assert abs(sim[y > 0].mean() - O.keep_rates(y, 0.7)[y > 0].mean()) < 0.01
