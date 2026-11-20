"""059 T010: the CCA recovers a planted relation and not a shuffled one; partialling removes a pure-volatility
relation; fold alignment undoes sign flips and reordering."""
from __future__ import annotations

import numpy as np

from research.fld import propose as P


def _data(n=20000, planted=True, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 10))
    Y = rng.normal(size=(n, 6))
    if planted:
        Y[:, 2] += 0.5 * X[:, 3]                 # one future statistic predictable from one input
    return X, Y


def _oos(X, Y, lam=0.1, k=2):
    h = len(X) // 2
    Xs, mx, sx = P._std(X[:h]); Ys, my, sy = P._std(Y[:h])
    a, b, rho = P.cca(Xs, Ys, lam, k)
    Xt, _, _ = P._std(X[h:], mx, sx); Yt, _, _ = P._std(Y[h:], my, sy)
    u, v = Xt @ a, Yt @ b
    return np.corrcoef(u[:, 0], v[:, 0])[0, 1], b, Yt, v


def test_planted_relation_is_recovered_out_of_sample():
    r, b, Yt, v = _oos(*_data())
    assert r > 0.3
    s = P._struct(v[:, 0], Yt)
    assert np.argmax(np.abs(s)) == 2


def test_no_relation_gives_chance():
    X, Y = _data(planted=False)
    r, *_ = _oos(X, Y)
    assert abs(r) < 0.05


def test_partialling_removes_a_pure_volatility_relation():
    rng = np.random.default_rng(3)
    n = 20000
    X = rng.normal(size=(n, 8))
    vol = np.abs(X[:, 0]) + 0.3 * rng.normal(size=n)           # predictable volatility
    Y = np.column_stack([vol + 0.1 * rng.normal(size=n), 0.8 * vol + rng.normal(size=n), rng.normal(size=n)])
    V = vol[:, None]
    Xq = np.column_stack([X, np.abs(X)])                         # inputs can express |x|
    r_raw, *_ = _oos(Xq, Y)
    Yr, _ = P._residualise(Y[: n // 2], V[: n // 2], Y, V)
    r_par, *_ = _oos(Xq, Yr[:, 1:])
    assert r_raw > 0.3 and abs(r_par) < 0.05


def test_alignment_undoes_sign_flip_and_reordering():
    rng = np.random.default_rng(5)
    ref = rng.normal(size=(3, 12))
    S = np.vstack([-ref[2], ref[0], ref[1]]) + 0.05 * rng.normal(size=(3, 12))
    idx, sg = P.align(ref, S)
    assert idx == [1, 2, 0] and sg == [1.0, 1.0, -1.0]
