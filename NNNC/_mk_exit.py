# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Maker exits with a taker fallback (086, research/kraken_mx/preregistration.json). Execution only: every exit keeps
its own trigger and time; only the order changes. Backtests only.

  MX_ON        when a custom exit fires (take_profit, unclog_12h, unclog_1d, max_hold, ...) the sell is a post-only
               limit one tick ABOVE the decision candle's close (ceil to the tick, + 1 tick). It rests MX_REST_MIN
               minutes; then adjust_order_price re-prices it to that minute's open (a taker fill). Stops and ROI are
               unchanged (they replace a resting post, as freqtrade does). Needs order_types.exit = "limit" and an exit
               timeout longer than the rest (config_wf_krk_mkx*_1m.json).
  No lookahead: freqtrade tests a new exit order against the candle it was placed on; a post is never filled on its
  own candle (its high came before the decision). On 1-minute candles a price that steps over the ask between two
  minutes fills it at the ask (as the entry gap fill in _mk_exec.py).
  While a post rests no new custom exit is taken (live freqtrade does no exit checks while an exit order is open).
Every post, fill, fallback and fallback fill is logged to research/kraken_mx/sidecar/<class>.jsonl.
"""
import json
import math
from datetime import timedelta
from pathlib import Path

from _live_inputs import live_mode

SIDECAR = Path(__file__).resolve().parents[1] / "research" / "kraken_mx" / "sidecar"
_STARTED: set = set()
_POSTS: dict = {}        # (pair, order date) -> post price
_FALLBACKS: set = set()  # (pair, order date) of fallback orders


class MakerExitMixin:
    MX_ON = False
    MX_REST_MIN = 15
    MODEL_KEY_IGNORED = ("MX_ON", "MX_REST_MIN")
    MODEL_KEY_METHODS_IGNORED = ("custom_exit", "custom_exit_price", "adjust_order_price", "order_filled", "_mx_log",
                                 "_mx_bt", "_mx_patch", "_mx_live_reprice")

    def _mx_bt(self) -> bool:
        return self.MX_ON and self.dp.runmode.value == "backtest"

    def _mx_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _mx_patch(self) -> None:
        from freqtrade.optimize import backtesting as bt

        if getattr(bt.Backtesting._try_close_open_order, "_mx_exit", False):
            return
        orig = bt.Backtesting._try_close_open_order

        def _try_close_open_order(self_bt, order, trade, current_date, row):
            if (order is not None and order.ft_order_side == trade.exit_side and not trade.is_short
                    and (trade.pair, order.order_date_utc) in _POSTS):
                if current_date <= order.order_date_utc:
                    return False                      # not on the candle the post was placed on
                if row[bt.LOW_IDX] > order.ft_price and row[bt.HIGH_IDX] >= order.ft_price:
                    row = list(row)
                    row[bt.LOW_IDX] = order.ft_price  # price stepped over the ask between two minutes
            return orig(self_bt, order, trade, current_date, row)

        _try_close_open_order._mx_exit = True
        bt.Backtesting._try_close_open_order = _try_close_open_order

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if self._mx_bt() and trade.select_order(trade.exit_side, True) is not None:
            return None
        return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)

    def custom_exit_price(self, pair, trade, current_time, proposed_rate, current_profit, exit_tag, **kwargs):
        if self.MX_ON and live_mode(self):
            tk = self._mk_tick(pair)
            p = math.ceil(proposed_rate / tk - 1e-9) * tk + tk
            self._mx_log({"event": "post", "live": True, "pair": pair, "open": trade.open_date_utc.isoformat(),
                          "time": current_time.isoformat(), "price": p, "bid": proposed_rate, "tick": tk,
                          "reason": exit_tag})
            return p
        if not self._mx_bt():
            return proposed_rate
        self._mx_patch()
        tk = self._mk_tick(pair, current_time)
        p = math.ceil(proposed_rate / tk - 1e-9) * tk + tk
        _POSTS[(pair, current_time)] = p
        self._mx_log({"event": "post", "pair": pair, "open": trade.open_date_utc.isoformat(), "time": current_time.isoformat(),
                      "price": p, "close": proposed_rate, "tick": tk, "reason": exit_tag})
        return p

    def adjust_order_price(self, trade, order, pair, current_time, proposed_rate, current_order_rate, entry_tag, side,
                           is_entry, **kwargs):
        if not is_entry and self.MX_ON and live_mode(self):
            return self._mx_live_reprice(trade, order, pair, current_time, proposed_rate, current_order_rate)
        if is_entry or not self._mx_bt():
            return super().adjust_order_price(trade=trade, order=order, pair=pair, current_time=current_time,
                                              proposed_rate=proposed_rate, current_order_rate=current_order_rate,
                                              entry_tag=entry_tag, side=side, is_entry=is_entry, **kwargs)
        if (pair, order.order_date_utc) not in _POSTS:
            return current_order_rate                 # a fallback order: leave it
        if current_time < order.order_date_utc + timedelta(minutes=self.MX_REST_MIN):
            return current_order_rate
        _FALLBACKS.add((pair, current_time))
        self._mx_log({"event": "fallback", "pair": pair, "open": trade.open_date_utc.isoformat(),
                      "post_time": order.order_date_utc.isoformat(), "at": current_time.isoformat(),
                      "price": current_order_rate, "new": proposed_rate})
        return proposed_rate

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        sup = getattr(super(), "order_filled", None)
        if sup:
            sup(pair, trade, order, current_time, **kwargs)
        if not self._mx_bt() or order.ft_order_side != trade.exit_side:
            return
        k = (pair, order.order_date_utc)
        ev = "fill" if k in _POSTS else ("fallback_fill" if k in _FALLBACKS else None)
        if ev:
            self._mx_log({"event": ev, "pair": pair, "open": trade.open_date_utc.isoformat(),
                          "order_time": order.order_date_utc.isoformat(), "at": current_time.isoformat(),
                          "price": float(order.ft_price)})

    def _mx_live_reprice(self, trade, order, pair, current_time, proposed_rate, current_order_rate):
        """091 dry-run / live: a resting exit post is re-priced to the bid (a taker sale) once it has rested
        MX_REST_MIN minutes; no in-memory state, so a restart keeps the same behaviour. A re-priced order that the bid
        has since moved below is re-priced again to the new bid; one at or below the bid is left to fill."""
        if current_time < order.order_date_utc + timedelta(minutes=self.MX_REST_MIN):
            return current_order_rate
        if current_order_rate <= proposed_rate:
            return current_order_rate
        self._mx_log({"event": "fallback", "live": True, "pair": pair, "open": trade.open_date_utc.isoformat(),
                      "post_time": order.order_date_utc.isoformat(), "at": current_time.isoformat(),
                      "price": current_order_rate, "new": proposed_rate})
        return proposed_rate
