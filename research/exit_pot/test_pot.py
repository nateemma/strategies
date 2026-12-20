"""088: the decision boundary (no lookahead) on a synthetic window."""
import pandas as pd

from research.exit_pot.pot import feature_row

T = pd.Timestamp("2024-01-01 12:00", tz="UTC")


def _w(rows):
    return pd.DataFrame(rows, columns=["ts", "price", "volume", "side", "otype", "trade_id"])


def test_boundary_and_truncation():
    t0 = T.timestamp()
    base = [(t0 - 600 + i, 10 + 0.01 * i, 1.0, "b" if i % 3 else "s", "l", i) for i in range(0, 600, 7)]
    inside = (t0 + 59.999, 11.0, 5.0, "s", "m", 10_001)
    outside = (t0 + 60.0, 50.0, 100.0, "b", "m", 10_002)
    full = _w(base + [inside, outside])
    f = feature_row(full, T, 11.0, 11.01, "take_profit")
    g = feature_row(_w(base + [inside]), T, 11.0, 11.01, "take_profit")
    assert f == g                                   # the trade at +60 s is not used
    h = feature_row(_w(base), T, 11.0, 11.01, "take_profit")
    assert h != g                                   # the trade at +59.999 s is used
    assert g["bal_1"] == -1.0 and g["empty_1"] == 0


def test_empty_minute():
    t0 = T.timestamp()
    w = _w([(t0 - 300, 10.0, 1.0, "b", "l", 1)])
    f = feature_row(w, T, 10.0, 10.01, "unclog_12h")
    assert f["bal_1"] == 0.0 and f["empty_1"] == 1 and f["is_time"] == 1.0
