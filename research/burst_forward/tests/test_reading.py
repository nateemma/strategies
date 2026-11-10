"""048: the R4 reading rule and bootstrap determinism."""
import numpy as np

from research.burst_forward.analyze import boot_ci, decide


def test_consistent():
    assert decide(2.0, 0.5, [-10.0, 40.0], 13) == "CONSISTENT"


def test_placebo_must_be_lower():
    assert decide(2.0, 2.5, [-10.0, 40.0], 13) == "INCONCLUSIVE"


def test_inconsistent_needs_interval_below_zero():
    assert decide(-2.0, 0.0, [-40.0, -1.0], 13) == "INCONSISTENT"
    assert decide(-2.0, 0.0, [-40.0, 5.0], 13) == "INCONCLUSIVE"


def test_too_few_bursts():
    assert decide(5.0, 0.0, [1.0, 9.0], 4) == "INCONCLUSIVE"


def test_bootstrap_deterministic():
    x = np.random.default_rng(1).normal(0.3, 2.5, 47)
    assert boot_ci(x) == boot_ci(x)
