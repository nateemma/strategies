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
Decisions are logged to research/kraken_hold/sidecar/<class>.jsonl. Backtests only; dry/live would need live flags.
"""
import hashlib
import importlib
import json
import re
from datetime import timedelta
from pathlib import Path

import pandas as pd

from _crash_timing import episode_age_h

STRAT = Path(__file__).resolve().parents[1]
SIDECAR = STRAT / "research" / "kraken_hold" / "sidecar"
_STARTED: set = set()


class CrashHoldMixin:
    CH_ON = False
    CH_PL_SEED = None
    CH_SHARE_MODULE = "NNNC_CS_ARO_KN_G03_CH_SHARE"
    MODEL_KEY_IGNORED = ("CH_ON", "CH_PL_SEED", "CH_SHARE_MODULE")
    MODEL_KEY_METHODS_IGNORED = ("custom_stoploss", "_ch_log", "_ch_fold", "_ch_sel")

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
        return cache[k]

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        r = super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        if not (self.CH_ON or self.CH_PL_SEED is not None) or self.dp.runmode.value != "backtest":
            return r
        opened = trade.open_date_utc
        if not self._ch_sel(pair, opened):
            return r
        if after_fill:
            self._ch_log({"event": "hold", "pair": pair, "open": opened.isoformat(), "backstop": r})
            return r  # the book's grace backstop, set at the fill
        return 1.0  # keep the backstop: no post-grace tightening
