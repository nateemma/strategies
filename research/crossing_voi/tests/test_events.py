"""047 T003: crossing detection, the tie rule, windows and fires-within-h."""
import numpy as np
import pandas as pd

from research.crossing_voi.events import crossings, fires, window_ok


def _dates(n, gap_at=None):
    d = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    if gap_at is not None:
        d = d.append(pd.DatetimeIndex([])).delete(gap_at)
        d = pd.DatetimeIndex(list(d[:gap_at]) + [d[gap_at - 1] + pd.Timedelta(minutes=30 + 15 * i) for i in range(len(d) - gap_at)])
    return d


def test_tie_rule_and_clip():
    g = np.array([-0.5, -0.1, 0.0, 0.2, -0.3, np.nan, 0.4])
    up, dn = crossings(g)
    assert up.tolist() == [False, False, True, False, False, False, False]   # reaching 0 counts as at-or-above
    assert dn.tolist() == [False, False, False, False, True, False, False]   # NaN breaks the pair


def test_fires_matches_bruteforce():
    rng = np.random.default_rng(0)
    g = np.cumsum(rng.normal(size=500))
    g -= g.mean()
    up, _ = crossings(g)
    d = _dates(500)
    inv = np.zeros(500, bool)
    pos = np.arange(0, 480)
    for h in (1, 4, 16):
        w = window_ok(d, inv, pos, h)
        f = fires(up, w, pos, h)
        bf = np.array([int(up[p + 1:p + h + 1].any()) for p in pos])
        assert (f == bf).all()


def test_invalid_and_gap_windows():
    g = np.linspace(-1, 1, 50)
    up, _ = crossings(g)
    inv = np.zeros(50, bool)
    inv[20] = True
    d = _dates(50)
    pos = np.array([10, 18, 30])
    w = window_ok(d, inv, pos, 4)
    assert w.tolist() == [True, False, True]
    d2 = pd.DatetimeIndex(list(d[:25]) + list(d[25:] + pd.Timedelta(hours=1)))
    w2 = window_ok(d2, np.zeros(50, bool), np.array([22, 30]), 4)
    assert w2.tolist() == [False, True]
    assert fires(up, w, pos, 4)[1] == -1
