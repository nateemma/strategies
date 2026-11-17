"""056i: the ATR sizer mixin's stake rule on a synthetic analyzed dataframe."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[3] / "NNPredict"))
from _atr_sizer import AtrSizerMixin, atr_pct_roll_last, bb_width_last  # noqa: E402


class _Base:
    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, *a, **k):
        return min(proposed_stake, 1000.0)       # stands in for the liquidity cap


class _DP:
    def __init__(self, df):
        self.df = df

    def get_analyzed_dataframe(self, pair, tf):
        return self.df, None


def _df(n=300, vol=0.01, seed=0):
    r = np.random.default_rng(seed).normal(0, vol, n)
    c = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"),
                         "open": c, "high": c * 1.002, "low": c * 0.998, "close": c, "volume": 1.0})


def _strat(df, cut, **kw):
    cls = type("S", (AtrSizerMixin, _Base), {"MODEL_TRAIN_TIMERANGE": "k", "ATR_CUTS": {"k": cut},
                                              "timeframe": "15m", **kw})
    s = cls()
    s.dp = _DP(df)
    return s


def _stake(s):
    return s.custom_stake_amount("X/USDT", None, 1.0, 600.0, None, 5000.0, 1.0, "t", "long")


def test_hi_lo_and_cap():
    df = _df()
    v = atr_pct_roll_last(df)
    assert _stake(_strat(df, v * 0.9)) == 900.0          # hi: 1.5x
    assert _stake(_strat(df, v * 1.1)) == 300.0          # lo: 0.5x
    assert _stake(_strat(df, None)) == 600.0             # no cut: untouched
    assert _stake(_strat(df, v * 0.9, ATR_WEIGHTS=(1.0, 1.0))) == 600.0
    s = _strat(df, v * 0.9)
    assert s.custom_stake_amount("X/USDT", None, 1.0, 800.0, None, 5000.0, 1.0, "t", "long") == 1000.0


def test_matches_full_history_value():
    df = _df(n=5000)
    import talib.abstract as ta
    full = (ta.ATR(df, timeperiod=14) / df["close"]).rolling(20).mean().iloc[-1]
    assert abs(atr_pct_roll_last(df) - full) < 1e-12


def test_placebo_is_deterministic_and_near_half():
    df = _df(n=2000)
    ws = []
    for i in range(400, 2000):
        s = _strat(df.iloc[:i], 1.0, ATR_SOURCE="placebo")
        ws.append(_stake(s))
    assert set(ws) == {900.0, 300.0}
    assert 0.45 < np.mean(np.array(ws) == 900.0) < 0.55
    assert ws == [_stake(_strat(df.iloc[:i], 1.0, ATR_SOURCE="placebo")) for i in range(400, 2000)]


def test_zero_weight_is_zero_stake():
    df = _df()
    v = atr_pct_roll_last(df)
    assert _stake(_strat(df, v * 1.1, ATR_WEIGHTS=(1.0, 0.0))) == 0.0
    assert _stake(_strat(df, v * 0.9, ATR_WEIGHTS=(1.0, 0.0))) == 600.0


def test_r_tilt_table_and_placebo(tmp_path):
    df = _df()
    v = atr_pct_roll_last(df)
    bar = df["date"].iloc[-1]
    tab = pd.DataFrame({"pair": ["X/USDT"], "date": [bar], "train_timerange": ["k"], "prob": [0.7], "hi": [True]})
    f = tmp_path / "r.feather"
    tab.to_feather(f)
    keep = dict(ATR_WEIGHTS=(1.0, 0.0), R_SOURCE="table", R_TABLE=str(f))
    assert _stake(_strat(df, v * 0.9, **keep)) == 900.0           # kept, R hi -> 1.5x
    tab["hi"] = False
    tab.to_feather(f)
    assert _stake(_strat(df, v * 0.9, **keep)) == 300.0           # kept, R lo -> 0.5x
    assert _stake(_strat(df, v * 1.1, **keep)) == 0.0             # filtered: R never consulted
    assert _stake(_strat(df.iloc[:-1], v * 0.0, **keep)) == 600.0  # bar missing from the table -> x1
    p = _stake(_strat(df, v * 0.9, ATR_WEIGHTS=(1.0, 0.0), R_SOURCE="placebo", R_PLACEBO_SEED=201))
    assert p in (900.0, 300.0)


def test_bbw_source_matches_offline_definition():
    df = _df(n=500, seed=3)
    c = df["close"]
    off = (4 * c.rolling(20).std() / c.rolling(20).mean()).iloc[-1]
    assert abs(bb_width_last(df) - off) < 1e-12
    assert _stake(_strat(df, off * 0.9, ATR_SOURCE="bbw", ATR_WEIGHTS=(1.0, 0.0))) == 600.0
    assert _stake(_strat(df, off * 1.1, ATR_SOURCE="bbw", ATR_WEIGHTS=(1.0, 0.0))) == 0.0


def test_both_source_needs_both_cuts():
    df = _df(n=500, seed=4)
    a, b = atr_pct_roll_last(df), bb_width_last(df)
    kw = dict(ATR_SOURCE="both", ATR_WEIGHTS=(1.0, 0.0))
    assert _stake(_strat(df, a * 0.9, BW_CUTS={"k": b * 0.9}, **kw)) == 600.0
    assert _stake(_strat(df, a * 1.1, BW_CUTS={"k": b * 0.9}, **kw)) == 0.0
    assert _stake(_strat(df, a * 0.9, BW_CUTS={"k": b * 1.1}, **kw)) == 0.0


def test_bbw_volreg_needs_bbw_and_calm_off(tmp_path):
    """056q: keep iff bb_width > cut AND volreg at the signal bar >= VOLREG_CUT; the series matches RegimeState."""
    from _atr_sizer import volreg_series
    sys.path.append(str(Path(__file__).resolve().parents[3]))
    from utils import RegimeState as RS

    pairs = [f"P{i}/USDT" for i in range(6)]
    n = 3200
    frames = {}
    for i, p in enumerate(pairs):
        d = _df(n=n, vol=0.01 * (1 + 0.5 * np.sin(np.arange(n) / 400 + i)), seed=10 + i)
        d["date"] = pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC")
        d.to_feather(tmp_path / f"P{i}_USDT-15m.feather")
        frames[p] = d
    s = volreg_series(tmp_path, pairs)
    ref = RS.volreg(frames).sort_index()
    pd.testing.assert_series_equal(s, ref)
    df = frames[pairs[0]]
    bw = bb_width_last(df)
    vr = float(ref.iloc[-1])
    base = dict(ATR_SOURCE="bbw_volreg", ATR_WEIGHTS=(1.0, 0.0), config={"datadir": str(tmp_path),
                "exchange": {"pair_whitelist": pairs}})
    for cut_vr, want_on in ((vr * 0.9, True), (vr * 1.1, False)):
        cls_kw = {**base, "VOLREG_CUT": cut_vr, "_volreg": None}
        assert (_stake(_strat(df, bw * 0.9, **cls_kw)) > 0) == want_on
    assert _stake(_strat(df, bw * 1.1, **{**base, "VOLREG_CUT": vr * 0.9, "_volreg": None})) == 0.0


def test_bbw_placebo_needs_bbw_and_hash():
    df = _df(n=500, seed=5)
    bw = bb_width_last(df)
    kw = dict(ATR_SOURCE="bbw_placebo", ATR_WEIGHTS=(1.0, 0.0))
    assert _stake(_strat(df, bw * 0.9, ATR_PLACEBO_SHARE=0.0, **kw)) > 0     # hash >= 0 always
    assert _stake(_strat(df, bw * 0.9, ATR_PLACEBO_SHARE=1.0, **kw)) == 0.0  # hash >= 1 never
    assert _stake(_strat(df, bw * 1.1, ATR_PLACEBO_SHARE=0.0, **kw)) == 0.0


def test_cascade_count_upsizes_after_k_losing_pairs(monkeypatch):
    """056t: x CASCADE_W iff >= CASCADE_K distinct pairs closed at a loss earlier the same UTC day."""
    from types import SimpleNamespace as NS

    from freqtrade.persistence import Trade

    now = pd.Timestamp("2024-01-05 12:00", tz="UTC")
    closed = [NS(pair="A", close_date=now - pd.Timedelta(hours=1), close_profit_abs=-1.0),
              NS(pair="A", close_date=now - pd.Timedelta(hours=2), close_profit_abs=-1.0),   # same pair: counted once
              NS(pair="B", close_date=now - pd.Timedelta(hours=3), close_profit_abs=-2.0),
              NS(pair="C", close_date=now - pd.Timedelta(hours=13), close_profit_abs=-2.0),  # previous day
              NS(pair="D", close_date=now, close_profit_abs=-2.0),                            # not strictly before
              NS(pair="E", close_date=now - pd.Timedelta(hours=1), close_profit_abs=3.0)]     # a winner
    monkeypatch.setattr(Trade, "get_trades_proxy", staticmethod(lambda **k: closed))
    df = _df(n=500, seed=6)
    bw = bb_width_last(df)
    kw = dict(ATR_SOURCE="bbw", ATR_WEIGHTS=(1.0, 0.0), CASCADE_SOURCE="count", CASCADE_W=2.0)
    s2 = _strat(df, bw * 0.9, CASCADE_K=2, **kw)
    assert s2.losers_today(now) == 2
    assert s2.custom_stake_amount("X", now, 1.0, 150.0, 0, 1e9, 1, "", "long") == 300.0
    s3 = _strat(df, bw * 0.9, CASCADE_K=3, **kw)
    assert s3.custom_stake_amount("X", now, 1.0, 150.0, 0, 1e9, 1, "", "long") == 150.0
    s0 = _strat(df, bw * 1.1, CASCADE_K=2, **kw)                     # filtered out: stays 0
    assert s0.custom_stake_amount("X", now, 1.0, 150.0, 0, 1e9, 1, "", "long") == 0.0
