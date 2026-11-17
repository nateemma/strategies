"""057 T005: metrics are exact at the point estimate, CIs are sane and deterministic."""
import numpy as np
import pandas as pd
from research.model_check.core.stats import Days, decile_table, score_ci
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def _data(n=5000, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.Series(pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"))
    x = rng.normal(size=n)
    y = 0.3 * x + rng.normal(size=n)
    return dates, x, y


def test_rank_ic_exact_and_ci_contains_value():
    dates, x, y = _data()
    r = score_ci(Days.of(dates), x, y, "rank_ic")
    assert abs(r["value"] - spearmanr(x, y).statistic) < 1e-5
    assert r["ci"][0] < r["value"] < r["ci"][1]


def test_auc_and_bal_acc_exact():
    dates, x, y = _data()
    d = Days.of(dates)
    assert abs(score_ci(d, x, y, "auc")["value"] - roc_auc_score(y > 0, x)) < 1e-5
    assert abs(score_ci(d, x, y, "bal_acc")["value"] - balanced_accuracy_score(y > 0, x > 0)) < 1e-5


def test_null_signal_ci_contains_zero():
    dates, x, _ = _data()
    y = np.random.default_rng(9).normal(size=len(x))
    lo, hi = score_ci(Days.of(dates), x, y, "rank_ic")["ci"]
    assert lo < 0 < hi


def test_paired_difference_and_determinism():
    dates, x, y = _data()
    noisy = x + np.random.default_rng(1).normal(0, 3, len(x))
    a = score_ci(Days.of(dates), x, y, "rank_ic", against=(noisy, 0.0))
    b = score_ci(Days.of(dates), x, y, "rank_ic", against=(noisy, 0.0))
    assert a == b and a["ci"][0] > 0


def test_constant_score_is_unavailable():
    dates, x, y = _data()
    assert score_ci(Days.of(dates), np.zeros_like(x), y, "rank_ic")["status"].startswith("unavailable")


def test_deciles_monotone_for_skilled_score():
    dates, x, y = _data(n=20000)
    t = decile_table(Days.of(dates), x, 1e4 * 0.001 * y, np.zeros(len(x)), cost_bp=10.0)
    assert t["monotonicity"] > 0.9 and t["deciles"][9]["gross_bp"] > t["deciles"][0]["gross_bp"]
