"""045 T006: the pre-registered rules on synthetic data."""
import numpy as np

from research.indicator_voi import common as C
from research.indicator_voi import stats as S

ERAS = np.array(["E0"] * 300 + ["early"] * 300 + ["late"] * 300)


def test_threshold_ignores_pnl_and_bits_mark_unmatched():
    d = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    thr = S.threshold(d)
    assert thr == 2.5
    assert S.bits(d, thr).tolist() == [0, 0, -1, 1, 1]


def test_eligibility_reasons():
    b = np.ones(900, np.int8)
    assert S.eligibility(b, ERAS, "indicator")[1] == "degenerate"
    b[::2] = 0
    assert S.eligibility(b, ERAS, "indicator")[:2] == (True, None)
    assert S.eligibility(b, ERAS, "calendar")[1] == "calendar"
    b2 = b.copy()
    b2[600:700] = -1
    assert S.eligibility(b2, ERAS, "indicator")[1] == "coverage"


def test_direction_and_gain():
    net = np.array([1.0, 1.0, -1.0, -1.0])
    bit = np.array([0, 0, 1, 1])
    assert S.choose_direction(net, bit) == 0
    assert S.gain(net, bit == 0) == 1.0
    assert S.choose_direction(np.array([1.0, 1.0]), np.array([0, 1])) == 1   # tie -> 1


def test_shift_index_is_a_nonzero_rotation_and_seeded():
    u = S.shift_u(50)["late"]
    idx = S.shift_index(10, u)
    assert all(sorted(r) == list(range(10)) for r in idx)
    assert (idx[:, 0] != 0).all()
    assert np.array_equal(S.shift_u(50)["late"], u)


def _null(net, bit, u):
    nets = {e: net for e in C.ERAS}
    bs = {e: bit for e in C.ERAS}
    return S.shift_null(nets, bs, u)


def test_planted_bit_passes_and_random_bits_rarely_do():
    rng = np.random.default_rng(0)
    u = S.shift_u(300)
    n = 400
    net = rng.normal(0, 10, n)
    planted = (net > np.median(net)).astype(np.int8)
    nl = _null(net, planted, u)
    g = S.gain(net, planted == 1)
    assert all(g > np.percentile(nl[e], 99) for e in C.CONFIRM)
    passes = 0
    for _ in range(200):
        nets = {e: rng.normal(0, 10, n) for e in C.ERAS}
        bs = {e: (rng.random(n) > 0.5).astype(np.int8) for e in C.ERAS}
        d = S.choose_direction(nets["early"], bs["early"])
        nl = S.shift_null(nets, bs, u)
        ok = all(S.gain(nets[e], bs[e] == d) > np.percentile(nl[e], 99) for e in C.CONFIRM)
        passes += ok
    assert passes <= 3


def test_fixed_direction_null():
    rng = np.random.default_rng(1)
    net, bit = rng.normal(size=100), (rng.random(100) > 0.5).astype(np.int8)
    u = S.shift_u(20)
    a = S.shift_null({e: net for e in C.ERAS}, {e: bit for e in C.ERAS}, u, confirm=C.ERAS, rechoose=False, d_fixed=1)
    assert set(a) == set(C.ERAS) and len(a["early"]) == 20


def test_balanced_accuracy():
    y = np.array([1, 1, 1, 0])
    assert S.balanced_accuracy(y, np.array([1, 1, 0, 0])) == 0.5 * (2 / 3 + 1)
    assert np.isnan(S.balanced_accuracy(np.ones(3), np.ones(3)))


def test_stratified_gain():
    net = np.array([2.0, 0.0, 1.0, -1.0])
    keep = np.array([True, False, True, False])
    fwd = np.array([1.0, 1.0, -1.0, -1.0])
    assert S.stratified_gain(net, keep, fwd) == 1.0
