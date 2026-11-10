"""047 T005: stratified gain, its vectorised null, chance level, break-even."""
import numpy as np

from research.crossing_voi import stats as T
from research.indicator_voi import stats as S


def test_terciles():
    t = T.terciles(np.array([5.0, 1.0, np.nan, 3.0, 2.0, 4.0, 6.0]))
    assert t.tolist() == [2, 0, -1, 1, 0, 1, 2]


def test_stratified_gain_toy():
    net = np.array([1.0, 3.0, 10.0, 14.0, 20.0, 30.0])
    tert = np.array([0, 0, 1, 1, 2, 2])
    keep = np.array([False, True, False, True, True, False])
    # strata: (3-2)=1, (14-12)=2, (20-25)=-5 -> weighted mean (2*1+2*2+2*-5)/6
    assert abs(T.stratified_gain(net, keep, tert) - (-4 / 6)) < 1e-12


def test_null_matches_loop():
    rng = np.random.default_rng(3)
    n = {e: rng.normal(size=60) for e in ("early", "late", "E0")}
    b = {e: (rng.random(60) < 0.4).astype(np.int8) for e in n}
    t = {e: T.terciles(rng.normal(size=60)) for e in n}
    u = S.shift_u(50, seed=1)
    raw, strat = T.nulls(n, b, t, u, "early", ("late", "E0"))
    raw45 = S.shift_null(n, b, u)
    for e in ("late", "E0"):
        assert np.allclose(raw[e], raw45[e], equal_nan=True)
    be = b["early"].astype(bool)
    for k in range(5):
        Bk = be[S.shift_index(60, u["early"][k:k + 1])][0]
        d = 1 if n["early"][Bk].mean() >= n["early"][~Bk].mean() else 0
        bl = b["late"].astype(bool)[S.shift_index(60, u["late"][k:k + 1])][0]
        keep = bl if d == 1 else ~bl
        assert abs(strat["late"][k] - T.stratified_gain(n["late"], keep, t["late"])) < 1e-12


def test_breakeven():
    ba = np.array([1.0, 0.9, 0.8, 0.7])
    assert abs(T.breakeven(ba, np.array([3.0, 1.0, -1.0, -2.0])) - 0.85) < 1e-12
    assert T.breakeven(ba, np.array([-1.0, -1, -1, -1])) is None
