"""090: no lookahead in the facts, pair-consistent chooser accounting, and the training embargo."""
import numpy as np
import pandas as pd

from research.exit_dec.dec import chooser_gain, facts, last_bar, train_mask

T0 = pd.Timestamp("2024-01-01 00:00", tz="UTC")


def _bars(n: int, spike_after: pd.Timestamp | None = None) -> pd.DataFrame:
    idx = pd.date_range(T0, periods=n, freq="1min", tz="UTC")
    c = 100 + np.sin(np.arange(n) / 7.0)
    b = pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c}, index=idx)
    if spike_after is not None:
        b.loc[b.index > spike_after, ["open", "high", "low", "close"]] = 1e6
    return b


def _btc(n: int) -> pd.DataFrame:
    idx = pd.date_range(T0, periods=n, freq="15min", tz="UTC")
    c = 40000 + 10 * np.arange(n)
    return pd.DataFrame({"open": c, "high": c + 5, "low": c - 5, "close": c}, index=idx)


def _row(point, t, close):
    return dict(point=point, t=t, close_date=close, open_date=T0 + pd.Timedelta(minutes=30), open_rate=100.0,
                reason="unclog_1d" if point == "TIME" else "take_profit", crash=0.0, bear=0.0)


def test_last_bar_rules():
    t = T0 + pd.Timedelta(minutes=500)
    assert last_bar("TP", t, t + pd.Timedelta(minutes=9)) == t          # post bar closes at t + 60 s: usable
    assert last_bar("CUT", None, t) == t - pd.Timedelta(minutes=1)      # stop bar itself is not usable


def test_truncation_tp_and_cut():
    t = T0 + pd.Timedelta(minutes=600)
    full, btc = _bars(2000), _btc(200)
    for point in ("TP", "CUT"):
        r = _row(point, t, t + pd.Timedelta(minutes=5))
        L = last_bar(point, r["t"], r["close_date"])
        a = facts(full, btc, r)
        b = facts(full[full.index <= L], btc[btc.index + pd.Timedelta(minutes=15) <= L + pd.Timedelta(minutes=1)], r)
        c = facts(_bars(2000, spike_after=L), btc, r)                  # wild prices after L change nothing
        assert a == b == c


def test_chooser_gain_blocks_same_pair():
    d = pd.DataFrame({
        "key": ["f00|A", "f00|A", "f00|A", "f00|B"],
        "open_date": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 05:00", "2024-01-02 00:00", "2024-01-01 00:00"], utc=True),
        "hold_close": pd.to_datetime(["2024-01-01 12:00", "2024-01-01 20:00", "2024-01-02 03:00", "2024-01-01 02:00"], utc=True),
        "label": [3.0, 7.0, 1.0, -2.0]})
    hold = np.array([True, True, True, False])
    g = chooser_gain(d, hold)
    # row 1 opens at 05:00 while row 0 is held until 12:00 -> skipped (its net is inside row 0's label)
    assert g.tolist() == [3.0, 0.0, 1.0, 0.0]


def test_embargo():
    start = pd.Timestamp("2023-04-01", tz="UTC")
    known = pd.to_datetime(["2023-03-21 23:59", "2023-03-22 00:01", "2023-01-01 00:00"], utc=True)
    assert train_mask(pd.Series(known), start).tolist() == [True, False, True]
