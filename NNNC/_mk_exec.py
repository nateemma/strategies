# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Maker execution on a book (research/kraken_maker/preregistration_part2.json). Execution only: signals, stakes and
models are the book's own.

  MK_ENTRY     post-only entry: limit at P = min(signal-bar close, entry-bar open minus one tick); it rests for the
               entry bar only. At the next bar (adjust_order_price) an unfilled entry is
                 MK_FALLBACK False: cancelled (the trade is not taken)         -> arm E1
                 MK_FALLBACK True : re-priced to that bar's open (a taker fill) -> arm E2
               Needs an entry timeout longer than one bar (config_wf_krk_mk.json: 20 min); the config value overrides a
               strategy attribute, hence the separate config.
  MK_TP        take-profit as a resting limit sell: done through the params snapshot (roi {"0": 0.022}, freqtrade's
               ROI fills intra-bar at the target), not here; readout charges ROI exits the maker fee.
  MK_PL_SEED   E1 placebo: skip an entry (confirm_trade_entry False) iff sha256('mk|seed|pair|ISO signal date') as a
               uniform < E1's realised cancel share in this fold (MK_SHARE_MODULE.MK_SHARE_REALISED[seed][fold]).
Every priced entry (post), confirmed order (order: the volume check passed), cancel, fallback and placebo draw is logged to research/kraken_maker/sidecar/<class>.jsonl.
"""
import hashlib
import json
import math
import re
from datetime import timedelta
from pathlib import Path

SIDECAR = Path(__file__).resolve().parents[1] / "research" / "kraken_maker" / "sidecar"
_STARTED: set = set()
_MK_GAP_FILLS: list = []          # (pair, time) of entry fills made by _mk_patch_fill (logged as "gapfill")


class MakerMixin:
    MK_ENTRY = False
    MK_FALLBACK = False
    MK_PL_SEED = None
    MK_SHARE_MODULE = None
    MODEL_KEY_IGNORED = ("MK_ENTRY", "MK_FALLBACK", "MK_PL_SEED", "MK_SHARE_MODULE")
    MODEL_KEY_METHODS_IGNORED = ("custom_entry_price", "adjust_order_price", "confirm_trade_entry", "_mk_log",
                                 "_mk_tick", "_mk_signal_close", "_mk_fold", "_mk_bt", "_mk_patch_fill",
                                 "order_filled")

    def _mk_bt(self) -> bool:
        return self.dp.runmode.value in ("backtest", "dry_run", "live")

    def _mk_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _mk_tick(self, pair: str, current_time=None) -> float:
        """the price grid the order is rounded to: in backtests freqtrade's historic precision (monthly max decimals of
        the candles, backtesting.get_pair_precision), else the exchange's tick (amendment 1: AVAX's market tick 0.001
        vs its 0.01 candles rounded 'open - tick' back up to the open)"""
        from ccxt import TICK_SIZE

        if current_time is not None and self.dp.runmode.value == "backtest":
            from freqtrade.data.btanalysis.historic_precision import get_tick_size_over_time

            cache = self.__dict__.setdefault("_mk_hist_tick", {})
            if pair not in cache:
                cache[pair] = get_tick_size_over_time(self.dp.get_pair_dataframe(pair, self.timeframe).copy())
            v = cache[pair].asof(current_time)
            if v == v:
                return float(v)
        ex = self.dp._exchange
        prec = float(self.dp.market(pair)["precision"]["price"])
        return prec if ex.precision_mode_price == TICK_SIZE else 10.0 ** -prec

    def _mk_patch_fill(self) -> None:
        """1-minute check (preregistration_m1.json): freqtrade fills a limit order only if its price lies inside a candle
        (low <= price <= high). On 1m detail candles price can step THROUGH a resting bid between two minutes (one minute
        ends above it, the next trades wholly below), which the exchange fills at the bid. In backtests with
        timeframe_detail only, an open ENTRY order of a long trade is therefore also filled when the candle's high is
        below its price (the candle seen as reaching up to the bid). Exits, stops and the 15m backtest are unchanged."""
        if self.__class__.__dict__.get("_mk_patched") or not (self.dp.runmode.value == "backtest"
                                                               and self.config.get("timeframe_detail")):
            return
        from freqtrade.optimize import backtesting as bt

        if not getattr(bt.Backtesting._try_close_open_order, "_mk_gap_fill", False):
            orig = bt.Backtesting._try_close_open_order

            def _try_close_open_order(self_bt, order, trade, current_date, row):
                if (order is not None and order.ft_order_side == trade.entry_side and not trade.is_short
                        and row[bt.LOW_IDX] <= order.ft_price and row[bt.HIGH_IDX] < order.ft_price):
                    row = list(row)
                    row[bt.HIGH_IDX] = order.ft_price
                    _MK_GAP_FILLS.append((trade.pair, str(current_date)))
                return orig(self_bt, order, trade, current_date, row)

            _try_close_open_order._mk_gap_fill = True
            bt.Backtesting._try_close_open_order = _try_close_open_order
        type(self)._mk_patched = True

    def _mk_signal_close(self, pair: str, current_time) -> float:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        sig = current_time - timedelta(minutes=15)
        row = df[df["date"] == sig]
        return float(row["close"].iloc[-1]) if len(row) else float("nan")

    def _mk_fold(self) -> str:
        m = re.search(r"_(f\d{2})(?:_|$)", type(self).__name__)
        if not m:
            raise ValueError(f"{type(self).__name__}: no fold id in the class name")
        return m.group(1)

    def custom_entry_price(self, pair, trade, current_time, proposed_rate, entry_tag, side, **kwargs):
        if not self.MK_ENTRY or trade is not None or not self._mk_bt():
            return proposed_rate
        self._mk_patch_fill()
        tk = self._mk_tick(pair, current_time)
        sc = self._mk_signal_close(pair, current_time)
        p = math.floor(proposed_rate / tk + 1e-9) * tk - tk
        if math.isfinite(sc):
            p = min(p, sc)
        self._mk_log({"event": "post", "pair": pair, "time": current_time.isoformat(), "price": p,
                      "open": proposed_rate, "signal_close": sc, "tick": tk})
        return p

    def adjust_order_price(self, trade, order, pair, current_time, proposed_rate, current_order_rate, entry_tag, side,
                           is_entry, **kwargs):
        if not (self.MK_ENTRY and is_entry and self._mk_bt()) or trade.nr_of_successful_entries > 0:
            return current_order_rate
        # the post rests for its whole entry bar: with --timeframe-detail this is called on every detail candle, so act
        # only once the bar has closed (a no-op on 15m candles, where the first call is at the next bar)
        from freqtrade.exchange import timeframe_to_minutes

        if current_time < order.order_date_utc + timedelta(minutes=timeframe_to_minutes(self.timeframe)):
            return current_order_rate
        ev ="fallback" if self.MK_FALLBACK else "cancel"
        self._mk_log({"event": ev, "pair": pair, "time": trade.open_date_utc.isoformat(),
                      "at": current_time.isoformat(), "price": current_order_rate, "new": proposed_rate,
                      "stake": float(order.safe_remaining * current_order_rate)})
        return proposed_rate if self.MK_FALLBACK else None

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        sup = getattr(super(), "order_filled", None)
        if sup:
            sup(pair, trade, order, current_time, **kwargs)
        if self.MK_ENTRY and self._mk_bt() and _MK_GAP_FILLS and _MK_GAP_FILLS[-1] == (pair, str(current_time)):
            _MK_GAP_FILLS.pop()
            self._mk_log({"event": "gapfill", "pair": pair, "time": trade.open_date_utc.isoformat(),
                          "at": current_time.isoformat(), "price": float(order.ft_price)})

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        ok = super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side,
                                         **kwargs)
        if ok and self.MK_ENTRY and self._mk_bt():
            self._mk_log({"event": "order", "pair": pair, "time": current_time.isoformat(), "rate": rate})
        if not ok or self.MK_PL_SEED is None or not self._mk_bt():
            return ok
        import importlib

        q = importlib.import_module(self.MK_SHARE_MODULE).MK_SHARE_REALISED[int(getattr(self, "MODEL_SEED", 1))][self._mk_fold()]
        sig = current_time - timedelta(minutes=15)
        h = hashlib.sha256(f"mk|{self.MK_PL_SEED}|{pair}|{sig.isoformat()}".encode()).digest()
        skip = int.from_bytes(h[:8], "big") / 2.0 ** 64 < q
        self._mk_log({"event": "placebo", "pair": pair, "time": current_time.isoformat(), "skip": bool(skip)})
        return not skip
