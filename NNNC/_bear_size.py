# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Bear sizing (research/kraken_hold/preregistration.json amendment 4): while BTC is in a bear, an entry gets
BS_SCALE x the stake the book would place (never below min_stake). Every other entry, and every exit, is the book's own.

  BS_BEAR  "sma200": the entry's UTC day is BEAR (Kraken BTC/USDT daily close of the day before below its 200-day average)
           "dd30":   the signal bar (entry candle - 15 minutes) is BEAR (15-minute close > 20 % below the 30-day high)
           both from _crash_hold.bear_sets(); None = off
Decisions are logged to research/kraken_hold/sidecar/<class>.jsonl. Backtests only.
"""
import json
from datetime import timedelta
from pathlib import Path

import pandas as pd

from _crash_hold import bear_sets
from _live_inputs import bear_on, live_mode

SIDECAR = Path(__file__).resolve().parents[1] / "research" / "kraken_hold" / "sidecar"
_STARTED: set = set()


class BearSizeMixin:
    BS_BEAR = None
    BS_SCALE = 1.0
    MODEL_KEY_IGNORED = ("BS_BEAR", "BS_SCALE")
    MODEL_KEY_METHODS_IGNORED = ("custom_stake_amount", "_bs_log", "_bs_live")

    def _bs_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}_bs.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        stake = super().custom_stake_amount(pair, current_time, current_rate, proposed_stake, min_stake,
                                            max_stake, leverage, entry_tag, side, **kwargs)
        if self.BS_BEAR is not None and stake and live_mode(self):
            return self._bs_live(pair, current_time, stake, min_stake)
        if self.BS_BEAR is None or self.dp.runmode.value != "backtest" or not stake:
            return stake
        t = pd.Timestamp(current_time)
        if self.BS_BEAR == "sma200":
            bear = t.date() in bear_sets()["sma200"]
        else:
            bear = (t.floor("15min") - timedelta(minutes=15)) in bear_sets()["dd30"]
        out = max(stake * self.BS_SCALE, min_stake or 0.0) if bear else stake
        self._bs_log({"pair": pair, "time": t.isoformat(), "bear": bool(bear), "in": round(float(stake), 2),
                      "out": round(float(out), 2), "min": round(float(min_stake or 0.0), 2)})
        return out

    def _bs_live(self, pair, current_time, stake, min_stake):
        """091 dry-run / live: the entry's UTC day from the daily BTC/USD file; stale -> BEAR (quarter stake)"""
        if self.BS_BEAR != "sma200":
            raise ValueError("091 live path supports BS_BEAR = 'sma200' only")
        t = pd.Timestamp(current_time)
        bear, rec = bear_on(t.date(), t.date())
        out = max(stake * self.BS_SCALE, min_stake or 0.0) if bear else stake
        self._bs_log({"pair": pair, "time": t.isoformat(), "bear": bool(bear), "in": round(float(stake), 2),
                      "out": round(float(out), 2), "min": round(float(min_stake or 0.0), 2), "live": True,
                      "fresh": rec["fresh"], "default_applied": rec["default_applied"]})
        return out
