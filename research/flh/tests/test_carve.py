"""058 m1c: CARVE_FAM (Model Carving, fixed pressure) and L0_FAM (hard-concrete head / FFN-width gates)."""
from dataclasses import replace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def _carve(lam=1.3, **kw):
    from research.flh.carve import CarvedLoopTransformer

    mx.random.seed(0)
    return CarvedLoopTransformer(16, 5, 3, d=16, heads=2, layers=2, loops=2, lam=lam, **kw)


def _x(n=8):
    return mx.array(np.random.default_rng(0).normal(size=(n, 16, 5)).astype(np.float32))


def test_carve_shapes_and_gate_layout():
    m = _carve()
    p = m(_x())
    assert p.shape == (8, 3) and np.allclose(np.array(p).sum(1), 1, atol=1e-5)
    assert m.gates.shape == (8,) and np.allclose(np.array(m.gates), 0.1)          # 2 layers x 2 loops x 2 sublayers
    keys = dict(__import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(m.parameters()))
    assert "gates" in keys and "conn" in keys and not any(k.startswith("_") for k in keys)
    c = np.array(m.conn)
    assert np.allclose(c.sum(1), 0.5) and np.allclose(np.triu(c, 1), 0)


def test_zero_gate_removes_the_sublayer():
    m = _carve()
    m.eval()
    g = np.array(m.gates)
    g[2] = 0.0                                     # application 1's attention
    m.gates = mx.array(g)
    a = np.array(m(_x()))
    w = m.blocks[1].attn.q_proj.weight
    m.blocks[1].attn.q_proj.weight = w + 5.0        # block 1 attention also serves application 3 (gate 6 > 0) ...
    g[6] = 0.0
    m.gates = mx.array(g)
    b0 = np.array(m(_x()))
    m.blocks[1].attn.q_proj.weight = w
    b1 = np.array(m(_x()))
    assert np.allclose(b0, b1, atol=1e-6)          # ... so with both its applications gated off, its weights are inert
    assert not np.allclose(a, b1)


def test_pressure_window_and_permanent_removal():
    m = _carve(lam=1.3, carve_start=0.5, carve_end=4.0)
    assert float(mx.sum(m.pressure(0.2))) == 0 and float(mx.sum(m.pressure(4.0))) == 0
    p1, p2 = m.pressure(0.5), m.pressure(3.0)
    assert float(mx.sum(p1)) > float(mx.sum(p2)) > 0                      # pressure falls as the window runs out
    m._gg = mx.zeros((8,))                          # no loss gradient: pressure alone
    for s in range(400):
        m.post_update(1.0 + s / 400, 1e-4)
    g = np.array(m.gates)
    assert (g == 0).all() and np.array(m._dead).all()
    m._gg = mx.full((8,), -1.0)                    # a gradient pushing gates up cannot revive a removed one
    m.post_update(5.0, 1e-4)
    assert (np.array(m.gates) == 0).all()


def test_no_pressure_keeps_gates_and_conn_constraints():
    m = _carve(lam=0.0)
    m._gg = mx.zeros((8,))
    c = np.array(m.conn)
    c[3] = [2.0, -1.0, 1.0, 0.5, 0, 0, 0, 0][:c.shape[1]]
    m.conn = mx.array(c)
    for s in range(50):
        m.post_update(1.0 + s / 50, 1e-4)
    assert np.allclose(np.array(m.gates), 0.1, atol=1e-6)
    c = np.array(m.conn)
    assert (np.abs(c).sum(1) <= 1 + 1e-5).all() and (c.sum(1) <= 0.95 + 1e-5).all()


def _l0(lam=1.0):
    from research.flh.carve import L0GatedTransformer

    mx.random.seed(0)
    return L0GatedTransformer(16, 5, 3, d=32, heads=4, layers=2, lam=lam)


def test_l0_eval_is_deterministic_and_closed_gates_are_inert():
    from research.flh.carve import gate_report

    m = _l0()
    m.eval()
    a, b = np.array(m(_x())), np.array(m(_x()))
    assert np.allclose(a, b)
    hl = np.array(m.head_logit)
    hl[0, 1] = -20.0
    m.head_logit = mx.array(hl)
    r = gate_report(dict(__import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(m.parameters())))
    assert r["kind"] == "l0" and r["heads_open_per_layer"] == [3, 4] and r["ffn_width_open_per_layer"] == [128, 128]
    m.train()
    assert not np.allclose(np.array(m(_x())), np.array(m(_x())))          # training samples the gates


def test_l0_penalty_closes_gates_without_signal():
    m = _l0(lam=5.0)
    import mlx.nn as nn

    lg = nn.value_and_grad(m, lambda mm: mm.extra_loss())
    for _ in range(800):                          # Adam at L0_LR moves a logit ~0.01 / step
        _, g = lg(m)
        m.pre_update(g)
        m.post_update(1.0, 1e-4)
    ph, pf = m.open_prob()
    assert float(mx.max(ph)) < 0.5 and float(mx.max(pf)) < 0.5


@pytest.mark.slow
@pytest.mark.parametrize("arch, size", [("CARVE_FAM", "loop4c"), ("L0_FAM", "l0s")])
def test_new_archs_train_through_the_harness(tmp_path, arch, size):
    from research.flh.recipe import PRODUCTION
    from research.flh.tests.test_core import FOLD, _pairs
    from research.flh.train import build_model, predict_test, train_fold
    from research.flh.windows import fold_data

    fd = fold_data(_pairs(), FOLD, 8, 8)
    model = build_model(arch, size, 8, 2, seed=1)
    model.min_epochs = 2
    rec = train_fold(model, fd, replace(PRODUCTION, max_epochs=3, batch_size=256), 1, tmp_path)
    assert rec["best_epoch"] >= 2
    p = predict_test(model, fd)
    assert p.shape[1] == 3 and np.allclose(p.sum(1), 1, atol=1e-4)
