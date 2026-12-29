# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""The long side's rules on top of the NNNC width book (specs/122-long-short-class): crash hold, Bitcoin-bear stakes, volatility sizing
and the numbers learned at training. Same arithmetic as the research versions (NNNC/_crash_hold.py, _bear_size.py, _vol_tilt.py), worked
out from the run's own candles in every mode.

  crash hold        half of the long coins or more down 5 % or more over 16 bars, held for 8 bars: a long opened then keeps its wide
                    stop after the 24-hour grace period
  bear stakes       Bitcoin's last daily close below its 200-day average: stakes x BEAR_SCALE
  volatility sizing stake x 2p, p = share of the reference entries that were calmer than this one (64-bar volatility)
  learned numbers   band-width cut, agree threshold and volatility reference: see _calibration.py

In a dry or live run missing or old data uses the careful choice: no crash hold, bear stakes.
"""
import logging
from bisect import bisect_left, bisect_right
from datetime import timedelta

import numpy as np
import pandas as pd

from _history import HistoryMixin

log = logging.getLogger(__name__)
BAR = pd.Timedelta("15min")
VOL_BARS = 64


def crash_flags(closes: dict, lookback: int = 16, hold: int = 8, drop: float = -0.05, share: float = 0.5) -> pd.Series:
    r = pd.concat({p: c.pct_change(lookback) for p, c in closes.items()}, axis=1, sort=True)
    raw = (r <= drop).sum(axis=1) >= share * len(closes)
    return raw.astype(int).rolling(hold, min_periods=1).max().astype(bool)


def bear_days(daily_close: pd.Series, days: int = 200) -> pd.Series:
    """by UTC day: was the close of the day before below its average (all data up to that close)"""
    c = daily_close.dropna().sort_index()
    b = c < c.rolling(days).mean()
    return b.set_axis(c.index + pd.Timedelta("1D"))


def volatility(close) -> float:
    return float(np.diff(np.log(np.asarray(close, float)[-(VOL_BARS + 1):])).std(ddof=1))


def percentile(pool: list, v: float) -> float:
    return (bisect_left(pool, v) + bisect_right(pool, v)) / 2 / len(pool)


class LongBookMixin(HistoryMixin):
    LONG_STAKE = 900.0
    CRASH_HOLD = True
    BEAR_SCALE = 0.25                     # 1.0 = off
    VOL_TILT = True
    BEAR_PAIR = "BTC/USDT:USDT"
    MODEL_KEY_IGNORED = ("LONG_STAKE", "CRASH_HOLD", "BEAR_SCALE", "VOL_TILT", "BEAR_PAIR")
    MODEL_KEY_METHODS_IGNORED = ("custom_stake_amount", "custom_stoploss", "_running", "_crash_at", "_bear_on", "_held")

    def _running(self) -> bool:
        return self.dp.runmode.value in ("dry_run", "live")

    def _crash_at(self, bar: pd.Timestamp) -> bool:
        """worked out afresh at every decision: in a backtest freqtrade only hands out candles up to the simulated moment"""
        closes = {}
        for p in self.training_whitelist():
            d = self.dp.get_pair_dataframe(p, self.timeframe).tail(200)
            d = d[d["volume"] > 0]
            closes[p] = d["close"].set_axis(pd.DatetimeIndex(d["date"]))
        f = crash_flags(closes)
        if self._running():
            fresh = sum(len(c) > 0 and c.index[-1] >= bar - BAR for c in closes.values())
            if fresh < 0.8 * len(closes) or bar not in f.index:
                log.warning("crash flag: only %s of %s coins have fresh candles; not used", fresh, len(closes))
                return False
        return bool(f.loc[bar])

    def _bear_on(self, t: pd.Timestamp) -> bool:
        """is the UTC day of `t` a bear day; missing or old data counts as a bear"""
        day = t.floor("1D")
        b = self.__dict__.get("_bears")
        if b is None or day not in b.index:
            try:
                b = self._bears = bear_days(self.history(self.BEAR_PAIR, "1d", 260)["close"])
            except Exception as e:  # noqa: BLE001 -- a failed download must not stop the bot
                if not self._running():
                    raise
                log.warning("Bitcoin's daily candles are missing (%s); using bear stakes", e)
                return True
        if day not in b.index or len(b.loc[:day]) < 200:
            if not self._running():
                raise ValueError(f"{self.BEAR_PAIR}: 200 daily candles before {day.date()} are needed")
            log.warning("Bitcoin's daily candles end before %s or are too few; using bear stakes", day.date())
            return True
        return bool(b.loc[day])

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake, leverage, entry_tag, side,
                            **kwargs):
        if max_stake < self.LONG_STAKE:
            return 0                                   # the wallet is full: refused, as freqtrade does with a fixed stake
        t, m = pd.Timestamp(current_time), 1.0
        if self.VOL_TILT and self.learned()["volatility"]:
            d = self.dp.get_analyzed_dataframe(pair, self.timeframe)[0]
            m = 2 * percentile(self.learned()["volatility"], volatility(d["close"]))
        stake = super().custom_stake_amount(pair, current_time, current_rate, self.LONG_STAKE * m, min_stake, max_stake, leverage,
                                            entry_tag, side, **kwargs)
        if stake and self.BEAR_SCALE != 1.0 and self._bear_on(t):
            stake = max(stake * self.BEAR_SCALE, min_stake or 0.0)
        return min(stake, max_stake)

    def _held(self, trade) -> bool:
        """was this long opened during a crash; decided once, kept with the trade so that a restart cannot change it"""
        cache = self.__dict__.setdefault("_hold", {})
        k = (trade.pair, trade.open_date_utc)
        if k not in cache:
            v = trade.get_custom_data("crash_hold") if self._running() else None
            if v is None:
                v = self._crash_at(pd.Timestamp(trade.open_date_utc).floor("15min") - timedelta(minutes=15))
                if self._running():
                    trade.set_custom_data("crash_hold", v)
            cache[k] = v
        return cache[k]

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        r = super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        if self.CRASH_HOLD and self._held(trade) and not after_fill:
            return 1.0                                 # keep the wide stop set at the fill
        return r
