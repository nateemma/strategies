# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Crash-entry hold (research/kraken_hold/preregistration.json). 079-081: crash entries are the book's edge, and their
losses come from the exits: the -5 % cut when the 24-hour grace window ends, and the -27 % grace backstop. This mixin
lets a crash entry ride out the crash: after the grace window its stop stays at the -27 % backstop instead of snapping
to -5 %, so it leaves through the book's own exits (unclog_1d at break-even after 24 h, take-profit, ROI, the 10-day
max hold) or the backstop. Every other trade, and every entry rule, is the book's own.

  crash entry  the trade's signal bar (entry candle - 15 minutes) is flagged by 079's A1 breadth flag
               (research/kraken_crash/flags_A1.json), at any point of the crash
  CH_PL_SEED   placebo: a trade is held iff sha256('ch|seed|pair|ISO open') < q,
               q = CH_SHARE_MODULE.CH_SHARE[model seed][fold] (the share of g03's trades that are crash entries)
  CH_BEAR      bear switch (preregistration.json amendments 1 and 2; None = off): a crash entry is NOT held when
               "sma200": the fill's UTC day D is BEAR (Kraken BTC/USDT daily close of D-1 below the 200-day simple
                         average of daily closes up to D-1)
               "dd30":   at the signal bar, the BTC/USDT 15-minute close is more than 20 % below the highest
                         15-minute high of the 30 days up to and including that bar
Decisions are logged to research/kraken_hold/sidecar/<class>.jsonl. Backtests only; dry/live would need live flags.
"""
import hashlib
import importlib
import json
import os
import re
from datetime import timedelta
from pathlib import Path

import pandas as pd

from _crash_timing import episode_age_h
from _live_inputs import bear_on, crash_flag_at, live_mode, signal_bar

STRAT = Path(__file__).resolve().parents[1]
SIDECAR = STRAT / "research" / "kraken_hold" / "sidecar"
BTC = Path(os.environ.get("FT_BEAR_BTC") or STRAT.parent / "data" / "kraken_priced" / "BTC_USDT-15m.feather")   # override: 082 amendment 5 (f15)
_STARTED: set = set()
_BEAR: dict = {}


def bear_sets() -> dict:
    """{"sma200": set of BEAR UTC dates, "dd30": set of BEAR 15-minute bar times}, from Kraken BTC/USDT prices only;
    each decision uses data up to the day before (sma200) or up to the signal bar (dd30)"""
    if not _BEAR:
        d = pd.read_feather(BTC)
        d["date"] = pd.to_datetime(d["date"], utc=True)
        d = d.set_index("date").sort_index()
        c = d["close"].resample("1D").last().dropna()
        prev_bear = (c < c.rolling(200).mean()).shift(1, fill_value=False)
        _BEAR["sma200"] = {t.date() for t, b in prev_bear.items() if b}
        dd = d["close"] < 0.8 * d["high"].rolling("30D").max()
        _BEAR["dd30"] = set(dd.index[dd.to_numpy()])
    return _BEAR


class CrashHoldMixin:
    CH_ON = False
    CH_PL_SEED = None
    CH_SHARE_MODULE = "NNNC_CS_ARO_KN_G03_CH_SHARE"
    CH_BEAR = None
    MODEL_KEY_IGNORED = ("CH_ON", "CH_PL_SEED", "CH_SHARE_MODULE", "CH_BEAR")
    MODEL_KEY_METHODS_IGNORED = ("custom_stoploss", "_ch_log", "_ch_fold", "_ch_sel", "_ch_live")

    def _ch_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _ch_fold(self) -> str:
        m = re.search(r"_(f\d{2})(?:_|$)", type(self).__name__)
        if not m:
            raise ValueError(f"{type(self).__name__}: no fold id in the class name")
        return m.group(1)

    def _ch_sel(self, pair: str, opened) -> bool:
        """is this trade held (cached per trade: the answer never changes over its life)"""
        cache = self.__dict__.setdefault("_ch_cache", {})
        k = (pair, opened)
        if k not in cache:
            if self.CH_PL_SEED is not None:
                q = importlib.import_module(self.CH_SHARE_MODULE).CH_SHARE[int(getattr(self, "MODEL_SEED", 1))][self._ch_fold()]
                h = hashlib.sha256(f"ch|{self.CH_PL_SEED}|{pair}|{opened.isoformat()}".encode()).digest()
                cache[k] = int.from_bytes(h[:8], "big") / 2.0 ** 64 < q
            else:
                sig = pd.Timestamp(opened).floor("15min") - timedelta(minutes=15)
                cache[k] = bool(pd.notna(episode_age_h([sig])[0]))
                if cache[k] and self.CH_BEAR is not None:
                    b = bear_sets()[self.CH_BEAR]
                    cache[k] = (pd.Timestamp(opened).date() if self.CH_BEAR == "sma200" else sig) not in b
        return cache[k]

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        r = super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        if self.CH_ON and self.CH_PL_SEED is None and live_mode(self):
            return self._ch_live(pair, trade, current_time, after_fill, r)
        if not (self.CH_ON or self.CH_PL_SEED is not None) or self.dp.runmode.value != "backtest":
            return r
        opened = trade.open_date_utc
        if not self._ch_sel(pair, opened):
            return r
        if after_fill:
            self._ch_log({"event": "hold", "pair": pair, "open": opened.isoformat(), "backstop": r})
            return r  # the book's grace backstop, set at the fill
        return 1.0  # keep the backstop: no post-grace tightening

    def _ch_live(self, pair, trade, current_time, after_fill, r):
        """091 dry-run / live: decide once at the fill from the live crash flag and store it on the trade (a restart
        cannot change it); stale input -> not held. Same stop logic as the backtest branch."""
        hold = trade.get_custom_data("ch_hold")
        if hold is None:
            if not after_fill:
                return r      # no decision yet (fill not seen): the book's own stop
            flagged, rec = crash_flag_at(self, signal_bar(trade.open_date_utc), pd.Timestamp(current_time))
            hold = bool(flagged)
            if hold and self.CH_BEAR is not None:
                if self.CH_BEAR != "sma200":
                    raise ValueError("091 live path supports CH_BEAR = 'sma200' only")
                bear, _ = bear_on(pd.Timestamp(trade.open_date_utc).date(), pd.Timestamp(current_time).date())
                hold = not bear
            trade.set_custom_data("ch_hold", hold)
            self._ch_log({"event": "live_decide", "pair": pair, "open": trade.open_date_utc.isoformat(), "hold": hold,
                          **{k: rec[k] for k in ("fresh", "flagged", "default_applied")}})
        if not hold or after_fill:
            return r
        return 1.0
