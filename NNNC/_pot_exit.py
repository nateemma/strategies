# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Candle-only post-or-take on maker exits (088 option 1, research/kraken_hold/preregistration.json amendment 8).
Backtests only. Sits on an MX class (MakerExitMixin): when a custom exit fires, a frozen logistic rule
(research/exit_pot/models/candle_frozen.json) scores the decision minute's 1-minute candle; if it says take, the exit
is a limit at the close (fills on that minute, taker, as before MX); otherwise the MX post. Every decision is logged to
research/exit_pot/sidecar/<class>.jsonl.

Features (as research/exit_pot/pot.py): c_ret_1 = close / open - 1 and c_range_1 = high / low - 1 of the decision
minute, c_ret_5 = close / close 5 minutes earlier - 1, dist_bp = the MX post's distance from the close, is_tp, is_time.
The minute's bar is the 1-minute candle being processed (its close is the decision price): no later data is used.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
MODEL = HERE / "research" / "exit_pot" / "models" / "candle_frozen.json"
SIDECAR = HERE / "research" / "exit_pot" / "sidecar"
TIME_REASONS = {"unclog_12h", "unclog_1d", "max_hold"}
_STARTED: set = set()
_BARS: dict = {}


class CandlePotMixin:
    POT_ON = False
    MODEL_KEY_IGNORED = ("POT_ON",)
    MODEL_KEY_METHODS_IGNORED = ("custom_exit_price", "_pot_bar", "_pot_log")

    def _pot_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _pot_bar(self, pair: str) -> pd.DataFrame:
        if pair not in _BARS:
            dd = Path(self.config["datadir"])
            _BARS[pair] = pd.read_feather(dd / f"{pair.replace('/', '_')}-1m.feather").set_index("date")
        return _BARS[pair]

    def custom_exit_price(self, pair, trade, current_time, proposed_rate, current_profit, exit_tag, **kwargs):
        if not (self.POT_ON and self._mx_bt()):
            return super().custom_exit_price(pair, trade, current_time, proposed_rate, current_profit, exit_tag, **kwargs)
        m = getattr(type(self), "_pot_model", None)
        if m is None:
            m = type(self)._pot_model = json.loads(MODEL.read_text())
        b = self._pot_bar(pair)
        t = pd.Timestamp(current_time)
        r = b.loc[t] if t in b.index else None
        if r is None:                                   # no bar: keep MX
            self._pot_log({"event": "no_bar", "pair": pair, "time": t.isoformat()})
            return super().custom_exit_price(pair, trade, current_time, proposed_rate, current_profit, exit_tag, **kwargs)
        p5 = b.close.asof(t - pd.Timedelta(minutes=5))
        tk = self._mk_tick(pair, current_time)
        post = math.ceil(proposed_rate / tk - 1e-9) * tk + tk
        x = [float(r.close / r.open - 1), float(r.high / r.low - 1),
             float(r.close / p5 - 1) if p5 == p5 and p5 else 0.0, 1e4 * (post - proposed_rate) / proposed_rate,
             float(exit_tag == "take_profit"), float(exit_tag in TIME_REASONS)]
        z = m["intercept"] + sum(c * (v - mu) / s for c, v, mu, s in zip(m["coef"], x, m["mean"], m["scale"]))
        p = float(1 / (1 + np.exp(-z)))
        take = bool(p * m["mean_saving_bp_not_maker"] + (1 - p) * m["mean_saving_bp_maker"] > 0)
        self._pot_log({"event": "decision", "pair": pair, "open": trade.open_date_utc.isoformat(), "time": t.isoformat(),
                       "close": proposed_rate, "bar_close": float(r.close), "take": take, "p": p, "feats": x,
                       "reason": exit_tag})
        if take:
            return proposed_rate                       # sell now: a limit at the close fills on this minute (taker)
        return super().custom_exit_price(pair, trade, current_time, proposed_rate, current_profit, exit_tag, **kwargs)
