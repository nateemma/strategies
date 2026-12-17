# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Crash-exposure limits (research/kraken_expo/preregistration.json). Crash entries are kept (079 showed they are the
book's edge); only the exposure taken in them is limited. Crash = the signal bar is flagged in
research/kraken_crash/flags_<CE_DEF>.json (079's definitions, computed from closes at or before each bar).

  CE_MODE "S"  stake: an entry at a flagged signal bar gets CE_SCALE x the book's stake (custom_stake_amount)
  CE_MODE "K"  cap: at a flagged signal bar, the entry is refused (confirm_trade_entry) while >= CE_K open trades were
               themselves entered at flagged signal bars; a refused signal may enter on a later bar
  CE_PL_SEED   placebo (with CE_MODE):
                 S  the stake of an entry is scaled iff sha256('ce|S|seed|pair|ISO signal') as a uniform < q
                 K  the flagged bars of an A1-flagged signal run are removed iff sha256('ce|K|seed|pair|ISO run start')
                    < q (same unit as 079's A1 arm, at a share; get_entry_conditions)
               q = CE_SHARE_MODULE.CE_SHARE_REALISED[mode][model seed][fold] (research/kraken_expo/expo.py share).
Decisions are logged to research/kraken_expo/sidecar/<class>.jsonl. Backtests only; dry/live would need live flags.
"""
import hashlib
import importlib
import json
import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[1]
FLAGS = STRAT / "research" / "kraken_crash"
SIDECAR = STRAT / "research" / "kraken_expo" / "sidecar"
_STARTED: set = set()
_FLAGS: dict = {}


class CrashExposureMixin:
    CE_MODE = None
    CE_DEF = "A1"
    CE_SCALE = 0.5
    CE_K = 3
    CE_PL_SEED = None
    CE_SHARE_MODULE = "NNNC_CS_ARO_KN_G03_CE_SHARE"
    MODEL_KEY_IGNORED = ("CE_MODE", "CE_DEF", "CE_SCALE", "CE_K", "CE_PL_SEED", "CE_SHARE_MODULE")
    MODEL_KEY_METHODS_IGNORED = ("get_entry_conditions", "custom_stake_amount", "confirm_trade_entry", "_ce_log",
                                 "_ce_flagged", "_ce_fold", "_ce_q", "_ce_u")

    def _ce_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _ce_flagged(self, signal) -> bool:
        if self.CE_DEF not in _FLAGS:
            _FLAGS[self.CE_DEF] = set(json.loads((FLAGS / f"flags_{self.CE_DEF}.json").read_text())["flagged"])
        return signal.strftime("%Y-%m-%dT%H:%M") in _FLAGS[self.CE_DEF]

    def _ce_fold(self) -> str:
        m = re.search(r"_(f\d{2})(?:_|$)", type(self).__name__)
        if not m:
            raise ValueError(f"{type(self).__name__}: no fold id in the class name")
        return m.group(1)

    def _ce_q(self) -> float:
        return importlib.import_module(self.CE_SHARE_MODULE).CE_SHARE_REALISED[self.CE_MODE][
            int(getattr(self, "MODEL_SEED", 1))][self._ce_fold()]

    def _ce_u(self, pair, when) -> float:
        h = hashlib.sha256(f"ce|{self.CE_MODE}|{self.CE_PL_SEED}|{pair}|{when.isoformat()}".encode()).digest()
        return int.from_bytes(h[:8], "big") / 2.0 ** 64

    def _ce_bt(self) -> bool:
        return self.dp.runmode.value == "backtest"

    # ---- S: stake -------------------------------------------------------------------------------------------------
    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        stake = super().custom_stake_amount(pair, current_time, current_rate, proposed_stake, min_stake,
                                            max_stake, leverage, entry_tag, side, **kwargs)
        if self.CE_MODE != "S" or not self._ce_bt() or not stake:
            return stake
        signal = current_time - timedelta(minutes=15)
        flagged = self._ce_flagged(signal)
        scale = (self._ce_u(pair, signal) < self._ce_q()) if self.CE_PL_SEED is not None else flagged
        out = max(stake * self.CE_SCALE, min_stake or 0.0) if scale else stake
        self._ce_log({"event": "stake", "pair": pair, "time": current_time.isoformat(), "flagged": bool(flagged),
                      "scaled": bool(scale), "stake": round(float(stake), 2), "out": round(float(out), 2)})
        return out

    # ---- K: cap ---------------------------------------------------------------------------------------------------
    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        ok = super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side,
                                         **kwargs)
        if not ok or self.CE_MODE != "K" or self.CE_PL_SEED is not None or not self._ce_bt():
            return ok
        if not self._ce_flagged(current_time - timedelta(minutes=15)):
            return ok
        from freqtrade.persistence import Trade

        n = sum(1 for t in Trade.get_trades_proxy(is_open=True)
                if self._ce_flagged(t.open_date_utc - timedelta(minutes=15)))
        if n >= self.CE_K:
            self._ce_log({"event": "cap", "pair": pair, "time": current_time.isoformat(), "open_crash": n})
            return False
        return ok

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        if self.CE_MODE != "K" or self.CE_PL_SEED is None or not self._ce_bt():
            return mask
        m = np.asarray(mask, dtype=bool).copy()
        dates = pd.to_datetime(dataframe["date"], utc=True)
        if self.CE_DEF not in _FLAGS:
            self._ce_flagged(dates.iloc[0])
        fl = m & dates.dt.strftime("%Y-%m-%dT%H:%M").isin(_FLAGS[self.CE_DEF]).to_numpy()
        start = m & ~np.r_[False, m[:-1]]
        run_id = np.cumsum(start)
        q = self._ce_q()
        veto = np.zeros(len(m), dtype=bool)
        n = 0
        for r in np.unique(run_id[fl]):
            i = int(np.flatnonzero(start & (run_id == r))[0])
            if self._ce_u(self.curr_pair, dates.iloc[i]) < q:
                veto |= fl & (run_id == r)
                n += 1
        self._ce_log({"event": "placebo", "pair": self.curr_pair, "q": q, "flagged_runs": int(len(np.unique(run_id[fl]))),
                      "runs_removed": n, "removed_bars": int(veto.sum())})
        m &= ~veto
        if getattr(self, "_st_tags", None) is not None:
            self._st_tags = self._st_tags.copy()
            self._st_tags[veto] = ""
        return pd.Series(m, index=dataframe.index)
