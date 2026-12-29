# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""The short side (specs/122-long-short-class, study 117's rule): its own coins, entry, size and exits.

  entry   every four hours, on a coin of `longshort.short_pairs`: the price stands near its 7-day low (the height above that low is in
          the lowest tenth of the coin's last 90 days of four-hourly values) and has fallen over 24 hours. No model.
  exits   price 8 % lower, price 4 % higher, or five days. Nothing else: none of the long side's exit rules applies to a short.
  size    SHORT_STAKE for a 10,000 wallet, no leverage, never added to.

Every freqtrade callback a short can reach is answered here before the long side sees it. Must come first in the bases.
"""
from datetime import timedelta

import numpy as np
import pandas as pd

from _history import HistoryMixin
from Framework.BaseStrategy import BaseStrategy

BAR = pd.Timedelta("15min")
LOW_BARS, FALL_BARS, RANK, RANK_MIN = 672, 96, 540, 360        # 7 days, 24 hours, 90 and 60 days of four-hourly values


def short_signal(close: pd.Series, clock: int, low: float = 0.1) -> pd.Series:
    """True on the last bar before each four-hourly check (hours clock, clock+4, ... UTC) at which a short may open.

    `close`: 15-minute closes by opening time. Holes of up to a day are filled with the last price; after a longer one the
    history starts again."""
    out = []
    close = close[~close.index.duplicated()]
    for _, c in close.groupby((close.index.to_series().diff() > pd.Timedelta("1D")).cumsum()):
        c = c.reindex(pd.date_range(c.index[0], c.index[-1], freq=BAR)).ffill()
        lc = np.log(c)
        height, fall = lc - lc.rolling(LOW_BARS).min(), lc.diff(FALL_BARS)
        t = c.index + BAR
        at = (t.hour * 60 + t.minute) % 240 == 60 * clock
        rank = height[at].rolling(RANK, min_periods=RANK_MIN).rank(pct=True)
        out.append(((rank <= low) & (fall[at] < 0)).reindex(c.index, fill_value=False))
    return pd.concat(out) if out else pd.Series(dtype=bool)


class ShortSideMixin(HistoryMixin):
    can_short = True

    LONGS_ON = True
    SHORTS_ON = True
    SHORT_CLOCK = 0               # hour of the first check of the day, 0 to 3 (UTC)
    SHORT_LOW = 0.1
    SHORT_STAKE = 300.0
    SHORT_TARGET = 0.08
    SHORT_STOP = 0.04
    SHORT_MAX_HOURS = 120
    SELL_LONG_ON_SHORT_SIGNAL = False
    SHORT_HISTORY_DAYS = 100

    MODEL_KEY_IGNORED = ("can_short", "LONGS_ON", "SHORTS_ON", "SHORT_CLOCK", "SHORT_LOW", "SHORT_STAKE", "SHORT_TARGET", "SHORT_STOP",
                         "SHORT_MAX_HOURS", "SELL_LONG_ON_SHORT_SIGNAL", "SHORT_HISTORY_DAYS")
    MODEL_KEY_METHODS_IGNORED = (
        "ft_bot_start", "training_whitelist", "advise_indicators", "populate_entry_trend", "populate_exit_trend", "leverage", "custom_stake_amount",
        "custom_entry_price", "custom_exit_price", "adjust_order_price", "confirm_trade_entry", "confirm_trade_exit", "custom_stoploss",
        "custom_exit", "min_roi_reached_entry", "should_exit", "adjust_trade_position", "_short_column", "_lists")

    # ------------------------------------------------------------------------------------------------ coins and market

    def _lists(self) -> tuple:
        x = self.config.get("longshort") or {}
        return tuple(x.get("long_pairs", ())), tuple(x.get("short_pairs", ()))

    def training_whitelist(self) -> list:
        """the model is trained on, and asked about, the long coins only"""
        L = set(self._lists()[0])
        return [p for p in self.dp.current_whitelist() if p in L]

    def ft_bot_start(self, **kwargs) -> None:
        # freqtrade's wrappers are overridden, not bot_start and populate_indicators: those two belong to the model's identity
        c = self.config
        name = str((c.get("exchange") or {}).get("name"))
        if str(getattr(c.get("trading_mode"), "value", c.get("trading_mode"))) != "futures" or name not in ("binance", "binanceusdm"):
            raise ValueError(f"{type(self).__name__} trades Binance global futures only (trading_mode futures, exchange binance), not {name}")
        L, S = self._lists()
        both, neither = set(L) & set(S), set(self.dp.current_whitelist()) - set(L) - set(S)
        if both or neither or not L:
            raise ValueError(f"longshort lists: on both sides {sorted(both)}, on no side {sorted(neither)}, long coins {len(L)}")
        super().ft_bot_start(**kwargs)

    # ------------------------------------------------------------------------------------------------ signals

    def _short_column(self, dataframe, pair: str) -> np.ndarray:
        h = self.history(pair, self.timeframe, self.SHORT_HISTORY_DAYS, dataframe)
        s = short_signal(h["close"], self.SHORT_CLOCK, self.SHORT_LOW)
        return s.reindex(pd.DatetimeIndex(dataframe["date"]).as_unit("ns"), fill_value=False).to_numpy(bool)

    def advise_indicators(self, dataframe, metadata):
        p = metadata["pair"]
        if p in self._lists()[1]:
            dataframe["short_signal"] = self._short_column(dataframe, p)
            return dataframe
        dataframe = super().advise_indicators(dataframe, metadata)
        if self.SELL_LONG_ON_SHORT_SIGNAL:
            dataframe["short_signal"] = self._short_column(dataframe, p)
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        if metadata["pair"] in self._lists()[1]:
            dataframe["enter_short"] = (dataframe["short_signal"] & (dataframe["volume"] > 0)).astype(int) if self.SHORTS_ON else 0
            dataframe["enter_tag"] = "short"
            return dataframe
        dataframe = super().populate_entry_trend(dataframe, metadata)
        if not self.LONGS_ON:
            dataframe["enter_long"] = 0
        return dataframe

    def populate_exit_trend(self, dataframe, metadata):
        if metadata["pair"] in self._lists()[1]:
            dataframe["exit_short"] = 0
            return dataframe
        return super().populate_exit_trend(dataframe, metadata)

    # ------------------------------------------------------------------------------------------------ orders

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs) -> float:
        return 1.0

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake, leverage, entry_tag, side,
                            **kwargs):
        if side == "short":
            if max_stake < self.SHORT_STAKE:
                return 0                               # the wallet is full: refused, never made smaller
            return BaseStrategy.custom_stake_amount(self, pair, current_time, current_rate, self.SHORT_STAKE, min_stake, max_stake,
                                                    leverage, entry_tag, side, **kwargs)
        return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake, min_stake, max_stake, leverage,
                                           entry_tag, side, **kwargs)

    def custom_entry_price(self, pair, trade, current_time, proposed_rate, entry_tag, side, **kwargs):
        if side == "short":
            return proposed_rate
        return super().custom_entry_price(pair, trade, current_time, proposed_rate, entry_tag, side, **kwargs)

    def custom_exit_price(self, pair, trade, current_time, proposed_rate, current_profit, exit_tag, **kwargs):
        if trade.is_short:
            return proposed_rate
        return super().custom_exit_price(pair, trade, current_time, proposed_rate, current_profit, exit_tag, **kwargs)

    def adjust_order_price(self, trade, order, pair, current_time, proposed_rate, current_order_rate, entry_tag, side, is_entry, **kwargs):
        if trade.is_short:
            return current_order_rate
        return super().adjust_order_price(trade=trade, order=order, pair=pair, current_time=current_time, proposed_rate=proposed_rate,
                                          current_order_rate=current_order_rate, entry_tag=entry_tag, side=side, is_entry=is_entry, **kwargs)

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs) -> bool:
        if side == "short":                            # the shared volume check only
            return BaseStrategy.confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs)
        return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs)

    def adjust_trade_position(self, trade, *args, **kwargs):
        return None if trade.is_short else super().adjust_trade_position(trade, *args, **kwargs)

    # ------------------------------------------------------------------------------------------------ exits

    def should_exit(self, trade, rate, current_time, *, enter, **kwargs):
        """a new short signal never delays a short's target (the long side ignores its target while its entry signal is on)"""
        return super().should_exit(trade, rate, current_time, enter=enter and not trade.is_short, **kwargs)

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        if not trade.is_short:
            return super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        if not after_fill:
            return None                                # set once, at the fill
        from freqtrade.strategy import stoploss_from_absolute

        return stoploss_from_absolute(trade.open_rate * (1 + self.SHORT_STOP), current_rate, is_short=True, leverage=trade.leverage)

    def min_roi_reached_entry(self, trade, trade_dur, current_time):
        """a short's target: the return, after fees and funding, that equals a price SHORT_TARGET below the entry"""
        if trade.is_short:
            return 0, trade.calc_profit_ratio(trade.open_rate * (1 - self.SHORT_TARGET))
        return super().min_roi_reached_entry(trade, trade_dur, current_time)

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if trade.is_short:
            return "short_time" if current_time - trade.open_date_utc >= timedelta(hours=self.SHORT_MAX_HOURS) else None
        if self.SELL_LONG_ON_SHORT_SIGNAL:
            last = self.dp.get_analyzed_dataframe(pair, self.timeframe)[0].iloc[-1]
            if last["short_signal"] and pd.Timestamp(last["date"]) + BAR > pd.Timestamp(trade.open_date_utc):
                return "short_signal"
        return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)

    def confirm_trade_exit(self, pair, trade, order_type, amount, rate, time_in_force, exit_reason, current_time, **kwargs) -> bool:
        if trade.is_short or exit_reason == "short_signal":
            return True
        return super().confirm_trade_exit(pair, trade, order_type, amount, rate, time_in_force, exit_reason, current_time, **kwargs)
