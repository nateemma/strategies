# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Agree-stake DOWNGRADE rules on a width-sizer book (research/kraken_dg/preregistration.json).

Entries and agree/disagree tags are the book's own. An ':agree' entry gets the DISAGREE stake instead when:
  "cap"     another FULL (agree) stake was opened, any OTHER pair, less than DG_CAP_HOURS before this entry; a full
            stake counts once its entry is confirmed (confirm_trade_entry passed), not when the stake is chosen
            (amendment 1: an entry the volume check rejected was counted, and blocked its own pair's retry);
  "market"  the median whitelist pair's return over DG_MKT_HOURS, at the signal candle, is <= DG_MKT_TH
            (needs >= DG_MIN_PAIRS pairs with a value; otherwise no downgrade);
  "both"    either of the two;
  "placebo" sha256('dg|DG_SEED|pair|ISO signal date') as a uniform < the arm's realised downgrade share in this fold
            (DG_SHARE_MODULE.DG_SHARE_REALISED[model seed][fold id]).
Stake only: the downgraded entry is still taken, at the stake the width sizer gives a ':disagree' tag.
Every agree decision is logged (pair, time, rule, downgraded) to research/kraken_dg/sidecar/<class>.jsonl for the
instrument check. Live-feasible: 24 h = 96 bars (< Kraken's 720-bar history).
"""
import hashlib
import json
import re
from datetime import timedelta
from pathlib import Path

import numpy as np

SIDECAR = Path(__file__).resolve().parents[1] / "research" / "kraken_dg" / "sidecar"
_STARTED: set = set()


class DowngradeMixin:
    DG_RULE = None
    DG_CAP_HOURS = 1
    DG_MKT_HOURS = 24
    DG_MKT_TH = -0.08
    DG_MIN_PAIRS = 6
    DG_SEED = None
    DG_SHARE_MODULE = None
    MODEL_KEY_IGNORED = ("DG_RULE", "DG_CAP_HOURS", "DG_MKT_HOURS", "DG_MKT_TH", "DG_MIN_PAIRS", "DG_SEED",
                         "DG_SHARE_MODULE")
    MODEL_KEY_METHODS_IGNORED = ("_dg_fold", "_dg_market", "_dg_cap", "_dg_placebo", "_dg_log", "_dg_decide",
                                 "confirm_trade_entry")

    def _dg_fold(self) -> str:
        m = re.search(r"_(f\d{2})(?:_|$)", type(self).__name__)
        if not m:
            raise ValueError(f"{type(self).__name__}: no fold id in the class name")
        return m.group(1)

    def _dg_market(self, signal) -> float:
        """median over whitelist pairs of close(signal) / close(signal - DG_MKT_HOURS) - 1 (last raw candles at or before)"""
        s = np.datetime64(signal.replace(tzinfo=None), "ns")
        b = np.datetime64((signal - timedelta(hours=self.DG_MKT_HOURS)).replace(tzinfo=None), "ns")
        cache = self.__dict__.setdefault("_dg_frames", {})
        rets = []
        for p in self.dp.current_whitelist():
            df = self.dp.get_pair_dataframe(p, self.timeframe)  # raw candles: the analysed frames of other pairs lag a bar in backtests
            if df is None or df.empty:
                continue
            if cache.get(p, (None,))[0] is not df:
                cache[p] = (df, df["date"].dt.tz_localize(None).to_numpy("datetime64[ns]"), df["close"].to_numpy(float))
            _, d, c = cache[p]
            i, j = np.searchsorted(d, s, side="right") - 1, np.searchsorted(d, b, side="right") - 1
            if j >= 0 and i > j and c[j] > 0:
                rets.append(c[i] / c[j] - 1.0)
        return float(np.median(rets)) if len(rets) >= self.DG_MIN_PAIRS else float("nan")

    def _dg_cap(self, pair, current_time) -> bool:
        full = self.__dict__.setdefault("_dg_full", [])
        return any(p != pair and current_time - t < timedelta(hours=self.DG_CAP_HOURS) for p, t in full)

    def _dg_placebo(self, pair, signal) -> bool:
        import importlib

        q = importlib.import_module(self.DG_SHARE_MODULE).DG_SHARE_REALISED[int(getattr(self, "MODEL_SEED", 1))][self._dg_fold()]
        h = hashlib.sha256(f"dg|{self.DG_SEED}|{pair}|{signal.isoformat()}".encode()).digest()
        return int.from_bytes(h[:8], "big") / 2.0 ** 64 < q

    def _dg_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _dg_decide(self, pair, current_time) -> bool:
        signal = current_time - timedelta(minutes=15)
        rec = {"pair": pair, "time": current_time.isoformat(), "rule": self.DG_RULE}
        if self.DG_RULE == "placebo":
            dg = self._dg_placebo(pair, signal)
        elif self.DG_RULE in ("cap", "market", "both"):
            cap = self._dg_cap(pair, current_time) if self.DG_RULE in ("cap", "both") else False
            mkt = self._dg_market(signal) if self.DG_RULE in ("market", "both") else float("nan")
            rec.update(cap=cap, market_ret=None if not np.isfinite(mkt) else round(mkt, 6))
            dg = bool(cap or (np.isfinite(mkt) and mkt <= self.DG_MKT_TH))
        else:
            raise ValueError(f"{type(self).__name__}: DG_RULE {self.DG_RULE!r}")
        self.__dict__.setdefault("_dg_pending", {})[pair] = (current_time, not dg)
        rec["downgraded"] = bool(dg)
        self._dg_log(rec)
        return dg

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        if (entry_tag and str(entry_tag).endswith(":agree") and self.dp.runmode.value in ("backtest", "dry_run", "live")
                and self._dg_decide(pair, current_time)):
            entry_tag = str(entry_tag).rsplit(":", 1)[0] + ":disagree"
        return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake, min_stake,
                                           max_stake, leverage, entry_tag, side, **kwargs)

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        ok = super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side,
                                         **kwargs)
        pend = self.__dict__.setdefault("_dg_pending", {}).pop(pair, None)
        if ok and pend is not None and pend[0] == current_time and pend[1]:
            self.__dict__.setdefault("_dg_full", []).append((pair, current_time))
        return ok
