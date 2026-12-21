# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""090 exit-decision arm (research/exit_dec/preregistration_arm.json). Backtests only. Sits on an MX class.

At the FIRST firing of a switched-on rule for a trade, a frozen per-fold model (research/exit_dec/models/arm/
<POINT>_<fold>.json, fitted as the 090 screen's primary model) decides hold vs exit from the facts at that minute
(research.exit_dec.dec.facts: the 1-minute bars up to the decision bar, BTC 15-minute bars closed by then, the trade's
own history, crash flag, BTC 200-day regime). The choice is kept for the rest of the trade:

  XD_TP    take-profit fires -> hold = take-profit off for this trade (as 089's XV_TP_OFF, per trade)
  XD_TIME  unclog_12h / unclog_1d fires -> hold = both suppressed for this trade; max hold still applies (XV_TIME_OFF)
  XD_PL_SEED  placebo: hold iff sha256('090arm|<POINT>|seed|pair|ISO open') < q, q = the arm's hold share in that fold
              (research/exit_dec/out/arm_share.json); no model is read

No model file for the fold (e.g. too little training data) -> the rule. Every decision is logged to
research/exit_dec/sidecar/<class>.jsonl.
"""
import dataclasses
import hashlib
import json
import re
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from _crash_hold import bear_sets
from _crash_timing import episode_age_h

STRAT = Path(__file__).resolve().parents[1]
if str(STRAT) not in sys.path:
    sys.path.insert(0, str(STRAT))
from research.exit_dec.dec import facts  # noqa: E402

MODELS = STRAT / "research" / "exit_dec" / "models" / "arm"
SIDECAR = STRAT / "research" / "exit_dec" / "sidecar"
SHARE = STRAT / "research" / "exit_dec" / "out" / "arm_share.json"
TIME_REASONS = ("unclog_12h", "unclog_1d")
_STARTED: set = set()
_DATA: dict = {}


class ExitDecMixin:
    XD_TP = False
    XD_TIME = False
    XD_PL_SEED = None
    MODEL_KEY_IGNORED = ("XD_TP", "XD_TIME", "XD_PL_SEED")
    MODEL_KEY_METHODS_IGNORED = ("_exit_params", "custom_exit", "_xd_decide", "_xd_log", "_xd_fold", "_xd_data")

    def _xd_bt(self) -> bool:
        return self.dp.runmode.value == "backtest"

    def _xd_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _xd_fold(self) -> str:
        m = re.search(r"_(f\d{2})(?:_|$)", type(self).__name__)
        if not m:
            raise ValueError(f"{type(self).__name__}: no fold id in the class name")
        return m.group(1)

    def _xd_data(self, pair: str):
        dd = Path(self.config["datadir"])
        for k, f in ((pair, f"{pair.replace('/', '_')}-1m.feather"), ("BTC15", "BTC_USDT-15m.feather")):
            if (dd, k) not in _DATA:
                d = pd.read_feather(dd / f)
                d["date"] = pd.to_datetime(d["date"], utc=True)
                _DATA[(dd, k)] = d.set_index("date").sort_index()
        return _DATA[(dd, pair)], _DATA[(dd, "BTC15")]

    def _xd_state(self) -> dict:
        return self.__dict__.setdefault("_xd_st", {})

    def _xd_decide(self, point: str, pair: str, trade, t, reason: str) -> bool:
        """hold? decided once per (point, trade) at the rule's first firing"""
        st = self._xd_state()
        k = (point, pair, trade.open_date_utc.isoformat())
        if k in st:
            return st[k]
        fold = self._xd_fold()
        rec = {"event": "decide", "point": point, "pair": pair, "open": k[2], "time": pd.Timestamp(t).isoformat(),
               "reason": reason, "fold": fold}
        if self.XD_PL_SEED is not None:
            q = json.loads(SHARE.read_text())[point][fold]
            h = hashlib.sha256(f"090arm|{point}|{self.XD_PL_SEED}|{pair}|{k[2]}".encode()).hexdigest()
            hold = int(h, 16) / 2 ** 256 < q
            rec.update(placebo=self.XD_PL_SEED, q=q)
        else:
            mf = MODELS / f"{point}_{fold}.json"
            m = json.loads(mf.read_text()) if mf.is_file() else {"fitted": False}
            if not m.get("fitted"):
                hold = False
                rec.update(model="none")
            else:
                o = pd.Timestamp(trade.open_date_utc)
                sig = o.floor("15min") - timedelta(minutes=15)
                bars, btc = self._xd_data(pair)
                r = {"point": point, "t": pd.Timestamp(t), "close_date": None, "open_date": o,
                     "open_rate": float(trade.open_rate), "reason": reason,
                     "crash": bool(pd.notna(episode_age_h([sig])[0])),
                     "bear": pd.Timestamp(t).date() in bear_sets()["sma200"]}
                f = facts(bars, btc, r)
                x = np.array([0.0 if f[c] != f[c] else f[c] for c in m["features"]])
                z = m["intercept"] + float(np.dot(m["coef"], (x - np.array(m["mean"])) / np.array(m["scale"])))
                p = 1 / (1 + np.exp(-z))
                hold = bool(p * m["mean_pos"] + (1 - p) * m["mean_neg"] > 0)
                rec.update(p=float(p), facts=f)
        rec["hold"] = bool(hold)
        st[k] = bool(hold)
        self._xd_log(rec)
        return bool(hold)

    def _xd_held(self, point: str, trade) -> bool:
        return self._xd_state().get((point, trade.pair, trade.open_date_utc.isoformat()), False)

    def _exit_params(self, trade=None):
        p = super()._exit_params(trade)
        if (self.XD_TP and trade is not None and not isinstance(self, type) and self._xd_bt()
                and self._xd_held("TP", trade)):
            return dataclasses.replace(p, take_profit=1e9)
        return p

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        r = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if not self._xd_bt():
            return r
        if self.XD_TP and r == "take_profit" and self._xd_decide("TP", pair, trade, current_time, r):
            r = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)  # TP now off
        if self.XD_TIME and r in TIME_REASONS and (self._xd_held("TIME", trade)
                                                   or self._xd_decide("TIME", pair, trade, current_time, r)):
            age_h = (current_time - self.trade_clock_start(trade)).total_seconds() / 3600.0
            return "max_hold" if age_h >= float(self.cexit_max_days.value) * 24.0 else None
        return r
