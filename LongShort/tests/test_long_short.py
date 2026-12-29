"""LongShort: the short side never reaches the long side's rules, start-up refusals, crash and bear rules, learned numbers.

    PYTHONPATH=.:NNNC:utils:LongShort ../../.venv/bin/python -m pytest LongShort/tests -q
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

import _short_side
from _calibration import CalibrationMixin, learn
from _history import HistoryMixin
from _long_book import LongBookMixin, bear_days, crash_flags, percentile, volatility
from _short_side import ShortSideMixin, short_signal

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
CALLBACKS = ["custom_stake_amount", "custom_entry_price", "custom_exit_price", "adjust_order_price", "confirm_trade_entry", "confirm_trade_exit",
             "custom_stoploss", "custom_exit", "min_roi_reached_entry", "adjust_trade_position", "advise_indicators", "populate_entry_trend",
             "populate_exit_trend"]


class LongSide:
    """stands for the long side: any call for a short is an error"""
    timeframe = "15m"

    def ft_bot_start(self, **k):
        self.started = True

    def should_exit(self, trade, rate, t, *, enter, **k):
        return enter


for _n in CALLBACKS:
    setattr(LongSide, _n, lambda self, *a, _n=_n, **k: ("long side", _n))


class S(ShortSideMixin, LongSide):
    def __init__(self, longs=("A/USDT:USDT",), shorts=("B/USDT:USDT",), **c):
        self.config = {"trading_mode": "futures", "exchange": {"name": "binance"}, "longshort": {"long_pairs": longs, "short_pairs": shorts}} | c
        self.dp = NS(current_whitelist=lambda: ["A/USDT:USDT", "B/USDT:USDT"], runmode=NS(value="backtest"))


SHORT = NS(is_short=True, open_rate=100.0, leverage=1.0, open_date_utc=T0, calc_profit_ratio=lambda r: 1 - r / 100)
LONG = NS(is_short=False, open_rate=100.0, leverage=1.0, open_date_utc=T0)


def test_a_short_uses_only_its_own_rules(monkeypatch):
    monkeypatch.setattr(_short_side.BaseStrategy, "custom_stake_amount", lambda self, p, t, r, stake, *a, **k: stake)
    monkeypatch.setattr(_short_side.BaseStrategy, "confirm_trade_entry", lambda self, *a, **k: "volume check")
    s, B = S(), "B/USDT:USDT"
    assert s.custom_stake_amount(B, T0, 100, 50, 5, 5000, 1, "short", "short") == 300
    assert s.custom_stake_amount(B, T0, 100, 50, 5, 200, 1, "short", "short") == 0
    assert s.custom_entry_price(B, None, T0, 7.0, "short", "short") == 7.0
    assert s.custom_exit_price(B, SHORT, T0, 7.0, 0, "x") == 7.0
    assert s.adjust_order_price(SHORT, None, B, T0, 9.0, 7.0, "short", "short", True) == 7.0
    assert s.confirm_trade_entry(B, "limit", 1, 100, "GTC", T0, "short", "short") == "volume check"
    assert s.confirm_trade_exit(B, SHORT, "market", 1, 100, "GTC", "roi", T0) is True
    assert s.adjust_trade_position(SHORT) is None
    assert s.custom_stoploss(B, SHORT, T0, 100, 0, False) is None
    assert s.custom_stoploss(B, SHORT, T0, 100, 0, True) == pytest.approx(0.04)
    assert s.min_roi_reached_entry(SHORT, 5, T0) == (0, pytest.approx(0.08))
    assert s.custom_exit(B, SHORT, T0 + timedelta(hours=119), 100, 0) is None
    assert s.custom_exit(B, SHORT, T0 + timedelta(hours=120), 100, 0) == "short_time"
    assert s.should_exit(SHORT, 100, T0, enter=True) is False


def test_a_long_reaches_the_long_side():
    s, A = S(), "A/USDT:USDT"
    assert s.custom_stoploss(A, LONG, T0, 100, 0, False)[0] == "long side"
    assert s.custom_exit(A, LONG, T0, 100, 0)[0] == "long side"
    assert s.min_roi_reached_entry(LONG, 5, T0)[0] == "long side"
    assert s.confirm_trade_exit(A, LONG, "market", 1, 100, "GTC", "roi", T0)[0] == "long side"
    assert s.should_exit(LONG, 100, T0, enter=True) is True
    assert s.training_whitelist() == [A]


def test_a_short_signal_can_sell_a_long_only_when_switched_on():
    s, A = S(), "A/USDT:USDT"
    d = pd.DataFrame({"date": pd.to_datetime([T0]), "short_signal": [True]})
    s.dp.get_analyzed_dataframe = lambda p, t: (d, None)
    assert s.custom_exit(A, LONG, T0, 100, 0)[0] == "long side"
    s.SELL_LONG_ON_SHORT_SIGNAL = True
    assert s.custom_exit(A, LONG, T0, 100, 0) == "short_signal"
    assert s.confirm_trade_exit(A, LONG, "market", 1, 100, "GTC", "short_signal", T0) is True
    assert s.custom_exit(A, NS(is_short=False, open_date_utc=T0 + timedelta(minutes=15)), T0, 100, 0)[0] == "long side"


@pytest.mark.parametrize("kw", [{"shorts": ("A/USDT:USDT", "B/USDT:USDT")}, {"shorts": ()}, {"trading_mode": "spot"}, {"exchange": {"name": "kraken"}}])
def test_start_up_refusals(kw):
    with pytest.raises(ValueError):
        S(**kw).ft_bot_start()


def test_start_up_accepts_a_good_setup():
    s = S()
    s.ft_bot_start()
    assert s.started


def test_short_signal_needs_history_low_and_a_fall():
    t = pd.date_range("2026-01-01", periods=96 * 100, freq="15min", tz="UTC")
    wave = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(3).normal(3e-5, .001, len(t)))), t)
    assert not short_signal(wave.iloc[:96 * 50], 0).any()
    falling = wave.copy()
    falling.iloc[-200:] = np.linspace(wave.iloc[-200], 60, 200)
    s = short_signal(falling, 0)
    assert s.iloc[-200:].any() and all((x.hour * 60 + x.minute) % 240 == 225 for x in s.index[s])


def test_crash_flags_need_half_the_coins_and_hold_eight_bars():
    t = pd.date_range("2026-01-01", periods=60, freq="15min", tz="UTC")
    c = {k: pd.Series(100.0, t) for k in "abcd"}
    c["a"] = c["a"].where(t < t[30], 94)
    assert not crash_flags(c).any()
    c["b"] = c["b"].where(t < t[30], 94)
    f = crash_flags(c)
    assert f.sum() == 16 + 7 and f.idxmax() == t[30]


def test_bear_days_use_the_day_before():
    c = pd.Series([100.0] * 210 + [50.0, 100.0], pd.date_range("2026-01-01", periods=212, tz="UTC"))
    b = bear_days(c)
    assert not b.iloc[209] and b.iloc[210] and b.index[210] == c.index[210] + pd.Timedelta("1D")


def test_volatility_percentile():
    assert percentile([1.0, 2.0, 3.0, 4.0], 2.5) == 0.5 and percentile([1.0, 2.0], 2.0) == 0.75
    r = np.random.default_rng(0).normal(0, .01, 64)
    assert volatility(np.exp(np.r_[0, np.cumsum(r)])) == pytest.approx(r.std(ddof=1))


def test_learned_numbers():
    rng, n = np.random.default_rng(1), 20000
    f = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"), "close": 100 * np.exp(np.cumsum(rng.normal(0, .002, n))),
                      "volume": 1.0, "guard_metric": rng.uniform(-1, 1, n), "bb_width": rng.uniform(0, .1, n), "p_buy": rng.uniform(0, 1, n)})
    x = learn([f], .3, .035, .9)
    assert x["cut"] == pytest.approx(.0935, abs=.002) and x["threshold"] == pytest.approx(.5, abs=.05) and x["volatility"] == sorted(x["volatility"])
    with pytest.raises(ValueError):
        learn([f.head(300)], .3, .035, .9)


def test_a_model_without_its_numbers_is_refused(tmp_path):
    class C(CalibrationMixin):
        def get_model_path(self):
            return str(tmp_path / "m" / "m.keras")

    with pytest.raises(ValueError, match="calibration.json is missing"):
        C().learned()


# ---------------------------------------------------------------------------------- dry and live runs, with a pretend exchange

class Exchange:
    def __init__(self, minutes, bars, fail=False):
        self.calls, self.minutes, self.bars, self.fail = 0, minutes, bars, fail

    def get_historic_ohlcv(self, pair, timeframe, since_ms, candle_type):
        self.calls += 1
        if self.fail:
            raise ConnectionError("no answer")
        end = pd.Timestamp.now(tz="UTC").floor(f"{self.minutes}min")
        t = pd.date_range(end=end, periods=self.bars, freq=f"{self.minutes}min")          # the last candle is still open
        return frame(t)


def frame(t, price=100.0):
    return pd.DataFrame({"date": t, "open": price, "high": price, "low": price, "close": price, "volume": 1.0})


class Live(HistoryMixin):
    def __init__(self, ex):
        self.config, self.dp = {"candle_type_def": "futures"}, NS(runmode=NS(value="dry_run"), _exchange=ex)


def test_live_history_is_fetched_once_and_extended():
    ex = Exchange(15, 5000)
    s = Live(ex)
    now = pd.Timestamp.now(tz="UTC").floor("15min")
    recent = frame(pd.date_range(end=now - pd.Timedelta("15min"), periods=200, freq="15min"), 90.0)
    h = s.history("B", "15m", 40, recent)
    assert h.index[-1] == now - pd.Timedelta("15min") and h.close.iloc[-1] == 90 and h.close.iloc[-300] == 100 and h.index.is_unique
    s.history("B", "15m", 40, recent)
    assert ex.calls == 1
    s._history[("B", "15m")] = h[h.index < now - pd.Timedelta("5D")]              # the bot was off for longer than its own candles reach
    s.history("B", "15m", 40, recent)
    assert ex.calls == 2


class Bear(LongBookMixin, Live):
    pass


def test_missing_bitcoin_candles_mean_bear_stakes_in_a_live_run():
    t = pd.Timestamp.now(tz="UTC")
    assert Bear(Exchange(1440, 300, fail=True))._bear_on(t) is True
    assert Bear(Exchange(1440, 150))._bear_on(t) is True
    assert Bear(Exchange(1440, 262))._bear_on(t) is False                        # a flat price is not below its average


def test_old_candles_mean_no_crash_hold_in_a_live_run():
    s = Bear(Exchange(15, 1))
    s.timeframe, s.training_whitelist = "15m", lambda: list("abcd")
    now = pd.Timestamp.now(tz="UTC").floor("15min")
    bar = now - pd.Timedelta("15min")

    def candles(end):
        d = frame(pd.date_range(end=end, periods=100, freq="15min"))
        d.loc[95:, "close"] = 90.0
        return lambda p, tf: d

    s.dp.get_pair_dataframe = candles(bar)
    assert s._crash_at(bar) is True
    s.dp.get_pair_dataframe = candles(bar - pd.Timedelta("2h"))
    assert s._crash_at(bar) is False


def test_the_crash_decision_is_kept_with_the_trade():
    s, kept = Bear(Exchange(15, 1)), {}
    trade = NS(pair="A", open_date_utc=T0, get_custom_data=kept.get, set_custom_data=kept.__setitem__)
    s._crash_at = lambda bar: True
    assert s._held(trade) is True and kept == {"crash_hold": True}
    again = Bear(Exchange(15, 1))
    again._crash_at = lambda bar: False
    assert again._held(trade) is True
