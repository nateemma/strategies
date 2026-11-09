import pandas as pd

from research.leak_oracle.bytecheck import compare


def _t(profits, pairs=("A/USDT", "B/USDT")):
    d = pd.Timestamp("2024-01-01", tz="UTC")
    n = len(pairs)
    return pd.DataFrame({"pair": list(pairs), "open_date": [d] * n,
                         "close_date": [d + pd.Timedelta(hours=i) for i in range(n)], "profit_abs": profits})


def test_identical():
    ok, msg = compare(_t([1.0, -2.0]), _t([1.0, -2.0]))
    assert ok and msg == "IDENTICAL n_trades=2"


def test_profit_difference_detected():
    ok, msg = compare(_t([1.0, -2.0]), _t([1.0, -2.0000001]))
    assert not ok and "row 1" in msg


def test_count_difference_detected():
    assert not compare(_t([1.0, -2.0]), _t([1.0], pairs=("A/USDT",)))[0]
