# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up (research/nnmt2/mt2tx/preregistration.json): exit at the barriers the triple-barrier label used.

The label (NNMT2_LR_RI_TBA.signal_labels, SIGNAL_TBATR) sets, at signal bar t, upper / lower = close[t] x (1 +/- k x
ATR14[t] / close[t]) (k = atr_scale, TrainingSignals._atr) and looks at close[t+1 .. t+horizon]: the first close at
or beyond a barrier decides it. This mixin trades that rule: on each candle, once the last CLOSED candle's close is
>= upper -> "barrier_up", <= lower -> "barrier_down", else once it is the horizon-th candle after the signal bar ->
"barrier_time". freqtrade fills a custom exit at the next candle's open, as it fills the entry after the signal bar.

Every other exit is off: custom_exit's take-profit / unclog / max-hold (not called), the exit signal
(enable_exit_signal False -- freqtrade skips custom_exit on a candle with an exit signal), ROI (minimal_roi 100).
The barrier exits skip the discretionary 1-hour hold (they are the rule, like a stop). custom_stoploss is unchanged:
inside the 24 h grace window it holds the grace level (-17%), so it acts only as a catastrophe stop.
Post-model: the base model's weights are reused (no method or attribute here is in the model key).
"""

from datetime import timedelta

import numpy as np

from Framework import TrainingSignals

REASONS = ("barrier_up", "barrier_down", "barrier_time")


class BarrierExitMixin:
    MODEL_KEY_IGNORED = ("BARRIER_EXIT", "minimal_roi", "sell_params")
    MODEL_KEY_METHODS_IGNORED = ("custom_exit", "confirm_trade_exit", "_barrier")
    BARRIER_EXIT = None  # {"horizon": bars, "atr_scale": k[, "floor": f]}; None -> the class's SIGNAL_TBATR
    minimal_roi = {"0": 100.0}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        base = next((k.sell_params for k in cls.__mro__[1:] if "sell_params" in k.__dict__), {})
        cls.sell_params = {**base, "enable_exit_signal": False}

    def _barrier(self, trade, df):
        """(signal date, upper, lower) for trade, cached; None if the signal bar is not in df."""
        cache = self.__dict__.setdefault("_barrier_cache", {})
        key = (getattr(trade, "id", None) or trade.pair, trade.open_date_utc)
        if key not in cache:
            from freqtrade.exchange import timeframe_to_minutes

            signal = trade.open_date_utc - timedelta(minutes=timeframe_to_minutes(self.timeframe))
            i = np.flatnonzero((df["date"] == signal).to_numpy())
            if not len(i):
                return None
            spec = self.BARRIER_EXIT or self.SIGNAL_TBATR
            c = float(df["close"].iloc[i[-1]])
            w = max(spec.get("floor", 1e-9), spec["atr_scale"] * TrainingSignals._atr(df.iloc[: i[-1] + 1])[-1] / max(c, 1e-12))
            cache[key] = (signal, c * (1.0 + w), c * (1.0 - w))
        return cache[key]

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        df, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
        b = self._barrier(trade, df)
        if b is None:
            return None
        signal, upper, lower = b
        last = df.iloc[-1]
        close = float(last["close"])
        if close >= upper:
            return "barrier_up"
        if close <= lower:
            return "barrier_down"
        from freqtrade.exchange import timeframe_to_minutes

        bars = (last["date"] - signal) / timedelta(minutes=timeframe_to_minutes(self.timeframe))
        horizon = (self.BARRIER_EXIT or self.SIGNAL_TBATR)["horizon"]
        return "barrier_time" if bars >= horizon else None

    def confirm_trade_exit(self, pair, trade, order_type, amount, rate, time_in_force, exit_reason, current_time,
                           **kwargs):
        if exit_reason in REASONS:
            return True
        return super().confirm_trade_exit(pair, trade, order_type, amount, rate, time_in_force, exit_reason,
                                          current_time, **kwargs)
