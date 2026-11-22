import pandas as pd
import pytest

from utils.HistoryStore import HistoryStore, OverlapMismatch


def _bars(start, n, px=1.0):
    d = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"date": d, "open": px, "high": px, "low": px, "close": px, "volume": 1.0})


def test_append_closed_bars_and_refuse_mismatch(tmp_path):
    s = HistoryStore(tmp_path)
    _bars("2026-01-01", 10).to_feather(tmp_path / "SOL_USD-15m.feather")
    new = _bars("2026-01-01 02:00", 6)                       # overlaps 2 bars, adds 4 (one still open)
    now = pd.Timestamp("2026-01-01 03:20", tz="UTC")
    assert s.append("SOL/USD", new, now=now) == 3            # 03:15 bar not closed at 03:20
    assert s.contiguous_tail("SOL/USD", now=now) == 13
    bad = _bars("2026-01-01 02:15", 2, px=2.0)
    with pytest.raises(OverlapMismatch):
        s.append("SOL/USD", bad, now=now)


def test_gap_refused(tmp_path):
    s = HistoryStore(tmp_path)
    _bars("2026-01-01", 4).to_feather(tmp_path / "SOL_USD-15m.feather")
    with pytest.raises(OverlapMismatch):
        s.append("SOL/USD", _bars("2026-01-01 03:00", 2), now=pd.Timestamp("2026-01-02", tz="UTC"))
