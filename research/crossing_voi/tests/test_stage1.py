"""047 T012: a return proxy passes raw but not stratified; a planted beyond-return event passes both."""
import numpy as np

from research.crossing_voi.stage1 import score
from research.indicator_voi import stats as S


def _world(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    era = np.array(["early"] * (n // 3) + ["late"] * (n // 3) + ["E0"] * (n - 2 * (n // 3)))
    fwd = rng.normal(size=n)
    return rng, era, fwd


def test_return_proxy_fails_stratified():
    rng, era, fwd = _world()
    net = 5 * fwd + rng.normal(scale=0.5, size=len(fwd))
    bit = (fwd + rng.normal(scale=0.05, size=len(fwd)) > 0).astype(np.int8)   # ~ the sign of the return
    r = score(bit, fwd, era, net, net, S.shift_u(300, seed=1))
    assert r["pass_raw"] and not r["pass"]


def test_planted_beyond_return_passes():
    rng, era, fwd = _world(1)
    bit = (rng.random(len(fwd)) < 0.4).astype(np.int8)
    net = 1.0 * fwd + 1.5 * bit + rng.normal(scale=1.0, size=len(fwd))
    r = score(bit, fwd, era, net, net, S.shift_u(300, seed=2))
    assert r["pass"] and r["kept_side"] == 1
