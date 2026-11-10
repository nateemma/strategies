"""052 bear fixes on the width book (research/bear_fixes/, from the 051 loss anatomy). Both default OFF.

A  ProfitLockMixin: once a CLOSED candle since entry has a high >= open_rate * (1 + PROFIT_LOCK_TRIGGER), the stop is
   raised to open_rate * (1 + PROFIT_LOCK_LEVEL) (break-even after fees). Keyed on closed candles only (the analysed
   dataframe ends at k-1; never trade.max_rate, which already holds candle k's high: EXIT_AND_BACKTEST_MECHANICS 1.1).
   It composes with the parent stop: the tighter of the two (freqtrade only tightens). Inside the grace window the
   parent returns 1.0 (no change); the lock still applies.
B  CascadeCapMixin: refuse a new entry while >= CASCADE_MIN_UNDERWATER open trades are at or below
   CASCADE_UNDERWATER (close of each pair's last closed candle vs the trade's open_rate).

Neutral settings (PROFIT_LOCK_TRIGGER = None, CASCADE_MIN_UNDERWATER = None) leave the parent byte-identical.
"""
from __future__ import annotations

import pandas as pd

from utils.ExitPolicy import STOP_AT_MARKET_RATIO


class ProfitLockMixin:
    PROFIT_LOCK_TRIGGER = None        # e.g. 0.01 (+1% closed-candle high)
    PROFIT_LOCK_LEVEL = 0.0025        # stop at open + 0.25% (covers the round-trip fee)
    MODEL_KEY_IGNORED = ("PROFIT_LOCK_TRIGGER", "PROFIT_LOCK_LEVEL")
    MODEL_KEY_METHODS_IGNORED = ("custom_stoploss", "_lock_reached")

    def _lock_reached(self, pair: str, trade) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or not len(df):
            return False
        held = df[pd.to_datetime(df["date"], utc=True) >= trade.open_date_utc]   # closed candles since the fill
        return bool(len(held) and float(held["high"].max()) >= trade.open_rate * (1.0 + self.PROFIT_LOCK_TRIGGER))

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        parent = super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        if self.PROFIT_LOCK_TRIGGER is None or after_fill or not trade.open_rate or not current_rate:
            return parent
        if not self._lock_reached(pair, trade):
            return parent
        lock = trade.open_rate * (1.0 + self.PROFIT_LOCK_LEVEL) / current_rate - 1.0
        if lock >= 0.0:
            lock = STOP_AT_MARKET_RATIO          # already at / below the lock: tightest representable stop
        if parent is None or parent >= 1.0:      # parent: no change
            return lock
        return max(parent, lock)                 # the tighter stop (ratios are negative)


class CascadeCapMixin:
    CASCADE_MIN_UNDERWATER = None     # e.g. 3 open trades
    CASCADE_UNDERWATER = -0.03        # each at or below -3%
    MODEL_KEY_IGNORED = ("CASCADE_MIN_UNDERWATER", "CASCADE_UNDERWATER")
    MODEL_KEY_METHODS_IGNORED = ("confirm_trade_entry", "underwater_count")

    def underwater_count(self) -> int:
        from freqtrade.persistence import Trade

        n = 0
        for t in Trade.get_trades_proxy(is_open=True):
            df, _ = self.dp.get_analyzed_dataframe(t.pair, self.timeframe)
            if df is None or not len(df) or not t.open_rate:
                continue
            if float(df["close"].iloc[-1]) / t.open_rate - 1.0 <= self.CASCADE_UNDERWATER:
                n += 1
        return n

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side,
                            **kwargs) -> bool:
        ok = super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side,
                                         **kwargs)
        if not ok or self.CASCADE_MIN_UNDERWATER is None:
            return ok
        return self.underwater_count() < self.CASCADE_MIN_UNDERWATER
