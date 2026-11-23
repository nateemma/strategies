"""Resting (maker) entry price, default OFF (specs/073-move-to-kraken T016; preregistration_phaseA.json A5 c_maker_entry).

`MAKER_ENTRY_BP = None` (default): `custom_entry_price` is exactly the parent's.

When set to k (basis points, k >= 0), a NEW entry's limit price is the signal-bar close x (1 - k / 10_000), the signal
bar being the last analyzed candle (the bar `confirm_trade_entry` reads). The config's entry order type must be
"limit" (freqtrade only asks for a custom entry price for limit orders). In a backtest freqtrade fills it on TOUCH
(entry candle low <= rate <= high) and an unfilled order expires with `unfilledtimeout`; the stricter THROUGH rule
(low <= rate x (1 - 1 bp)) is applied offline (research/venue_kraken/maker.py). Position adjustments (adds,
`trade` is not None) keep the parent's price: the space is about entries.
"""

from __future__ import annotations


class MakerEntryMixin:
    MAKER_ENTRY_BP: float | None = None
    MODEL_KEY_IGNORED = ("MAKER_ENTRY_BP",)
    MODEL_KEY_METHODS_IGNORED = ("custom_entry_price",)

    def custom_entry_price(self, pair, trade, current_time, proposed_rate, entry_tag, side, **kwargs):
        parent = super().custom_entry_price(pair=pair, trade=trade, current_time=current_time,
                                            proposed_rate=proposed_rate, entry_tag=entry_tag, side=side, **kwargs)
        k = self.MAKER_ENTRY_BP
        if k is None or trade is not None or side != "long":
            return parent
        df, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
        if df is None or not len(df):
            return parent
        return float(df["close"].iloc[-1]) * (1.0 - float(k) / 10_000.0)
