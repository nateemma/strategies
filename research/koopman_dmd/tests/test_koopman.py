"""050 US1: known-root recovery, chunked == batch, truncation causality, conjugate convention."""
import numpy as np
import pytest

import utils.KoopmanDMD as KD

SC = {"s_r": 0.003, "s_m": 0.01, "mu_v": 5.0, "s_v": 1.0}


def _ar2_prices(n=40000, r=0.95, period=24.0, seed=0):
    th = 2 * np.pi / period
    a1, a2 = 2 * r * np.cos(th), -r * r
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(2, n):
        x[t] = a1 * x[t - 1] + a2 * x[t - 2] + rng.normal(0, 0.003)
    close = 100 * np.exp(np.cumsum(x))
    vol = np.exp(rng.normal(5, 1, n))
    return close, vol, np.arange(n, dtype=np.int64)


def test_recovers_ar2_root_with_returns_only_dictionary():
    c, v, b = _ar2_prices()
    o, _ = KD.run(c, v, b, SC, kind="ar", half_life=20000)
    m, p = np.nanmedian(o["dom_modulus"][-5000:]), np.nanmedian(np.exp(o["dom_log_period"][-5000:]))
    assert abs(m - 0.95) < 0.02 and abs(p - 24.0) / 24.0 < 0.05


@pytest.mark.parametrize("kind", ["full", "ar"])
def test_chunked_equals_batch(kind):
    c, v, b = _ar2_prices(6000)
    b = b.copy()
    b[3000:] += 5                                    # a time gap
    c[1234] = np.nan
    full, _ = KD.run(c, v, b, SC, kind=kind, half_life=500)
    st, parts = None, []
    for a, z in ((0, 777), (777, 3001), (3001, 4500), (4500, 6000)):
        o, st = KD.run(c[a:z], v[a:z], b[a:z], SC, kind=kind, state=st, half_life=500)
        parts.append(o)
    for k, x in full.items():
        y = np.concatenate([p[k] for p in parts])
        assert np.allclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True), k


def test_truncation_causal():
    c, v, b = _ar2_prices(4000)
    full, _ = KD.run(c, v, b, SC, half_life=500)
    for j in (900, 2222, 3999):
        o, _ = KD.run(c[:j + 1], v[:j + 1], b[:j + 1], SC, half_life=500)
        for k, x in full.items():
            assert np.allclose(x[j], o[k][-1], rtol=1e-9, atol=1e-12, equal_nan=True), (k, j)


def test_dominant_conjugate_has_nonnegative_imag():
    c, v, b = _ar2_prices(20000)
    o, _ = KD.run(c, v, b, SC, kind="ar", half_life=5000)
    im = o["eig_im"][-1000:]
    re = o["eig_re"][-1000:]
    mod = np.hypot(re, im)
    j = np.nanargmax(mod + 1e-12 * (im >= 0), axis=1)
    assert (im[np.arange(len(j)), j] >= -1e-12).all()
    assert np.nanmean(o["dom_complex"][-1000:]) > 0.9
