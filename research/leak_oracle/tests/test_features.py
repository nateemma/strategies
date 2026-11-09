"""T027: truncation test (Constitution V). Every feature on data cut at T equals the full build on
every row <= T. A planted forward-reading column must fail the same test."""
import numpy as np
import pandas as pd
import pytest

from research.leak_oracle import features as F

PAIRS = ("BTC/USDT", "SOL/USDT")
CUTS = ("2022-06-15 07:45", "2024-03-01 12:00", "2025-11-20 23:45")
SPAN = pd.Timedelta(days=60)  # 60 days before each cut is plenty for every window used


def _slice(d, start, end):
    return d[(d["date"] >= start) & (d["date"] <= end)].reset_index(drop=True)


def _diff_cols(full: pd.DataFrame, cut: pd.DataFrame) -> list[str]:
    a = full.loc[cut.index]
    bad = []
    for c in cut.columns:
        x, y = a[c].to_numpy(float), cut[c].to_numpy(float)
        same = (np.isnan(x) & np.isnan(y)) | np.isclose(x, y, rtol=0, atol=1e-9)
        if not same.all():
            bad.append(c)
    return bad


@pytest.fixture(scope="module")
def raw():
    try:
        return {p: (F.load(p, "15m"), F.load(p, "1h")) for p in PAIRS}
    except FileNotFoundError:
        pytest.skip("market data not present")


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("cut", CUTS)
def test_every_feature_is_causal(raw, pair, cut):
    d15, d1h = raw[pair]
    t = pd.Timestamp(cut, tz="UTC")
    start = t - SPAN
    after = t + pd.Timedelta(days=20)
    full = F.build(pair, _slice(d15, start, after), _slice(d1h, start - pd.Timedelta(days=30), after))
    # the cut frame: 15m up to T; 1 h candles that CLOSED by T + 15 min
    cut15 = _slice(d15, start, t)
    cut1h = _slice(d1h, start - pd.Timedelta(days=30), t + pd.Timedelta(minutes=15) - pd.Timedelta(hours=1))
    cutf = F.build(pair, cut15, cut1h)
    assert set(cutf.columns) == set(F.COLUMNS)
    assert _diff_cols(full, cutf) == []


def test_planted_forward_column_fails(raw):
    d15, d1h = raw["BTC/USDT"]
    t = pd.Timestamp(CUTS[1], tz="UTC")
    full = d15[d15["date"] <= t + pd.Timedelta(days=1)].copy()
    full["fwd"] = full["close"].shift(-1)
    cut = d15[d15["date"] <= t].copy()
    cut["fwd"] = cut["close"].shift(-1)
    a = full.set_index("date").loc[cut["date"], ["fwd"]]
    b = cut.set_index("date")[["fwd"]]
    assert _diff_cols(a, b) == ["fwd"]
