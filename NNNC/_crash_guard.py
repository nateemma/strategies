# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Crash-entry guard (research/kraken_crash/preregistration.json). Entries only: a book's stakes, exits and models are
its own. Works on the entry signal (as NNNC_CS_VETO_KRK does), so a removed bar never becomes an order attempt.

  CG_DEF       "A1" | "A2": signal bars flagged in research/kraken_crash/flags_<CG_DEF>.json are removed (computed
               offline from closes at or before each bar, research/kraken_crash/crash.py flags). A signal run that
               continues after the flag clears can still enter.
  CG_PL_SEED   placebo (with CG_PL_DEF): whole signal runs are removed iff sha256('cg|def|seed|pair|ISO run start') as a
               uniform < the arm's realised removed-trade share in this fold and model seed
               (CG_SHARE_MODULE.CG_SHARE_REALISED[def][seed][fold] = 1 - arm trades / g03 trades).
Per pair, the removed bars / runs are logged to research/kraken_crash/sidecar/<class>.jsonl. Backtests only; dry/live
would need the flags computed live.
"""
import hashlib
import importlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "research" / "kraken_crash"
SIDECAR = ROOT / "sidecar"
_STARTED: set = set()
_FLAGS: dict = {}


class CrashGuardMixin:
    CG_DEF = None
    CG_PL_SEED = None
    CG_PL_DEF = None
    CG_SHARE_MODULE = "NNNC_CS_ARO_KN_G03_CG_SHARE"
    MODEL_KEY_IGNORED = ("CG_DEF", "CG_PL_SEED", "CG_PL_DEF", "CG_SHARE_MODULE")
    MODEL_KEY_METHODS_IGNORED = ("get_entry_conditions", "_cg_log", "_cg_flags", "_cg_fold")

    def _cg_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _cg_flags(self, d: str) -> set:
        if d not in _FLAGS:
            _FLAGS[d] = set(json.loads((ROOT / f"flags_{d}.json").read_text())["flagged"])
        return _FLAGS[d]

    def _cg_fold(self) -> str:
        m = re.search(r"_(f\d{2})(?:_|$)", type(self).__name__)
        if not m:
            raise ValueError(f"{type(self).__name__}: no fold id in the class name")
        return m.group(1)

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        if self.dp.runmode.value != "backtest" or (self.CG_DEF is None and self.CG_PL_SEED is None):
            return mask
        m = np.asarray(mask, dtype=bool).copy()
        dates = pd.to_datetime(dataframe["date"], utc=True)
        start = m & ~np.r_[False, m[:-1]]
        run_id = np.cumsum(start)
        if self.CG_DEF is not None:
            fl = self._cg_flags(self.CG_DEF)
            veto = m & dates.dt.strftime("%Y-%m-%dT%H:%M").isin(fl).to_numpy()
            rec = {"event": "guard", "pair": self.curr_pair, "signal_bars": int(m.sum()), "removed_bars": int(veto.sum()),
                   "runs": int(start.sum()), "runs_touched": int(len(np.unique(run_id[veto])))}
        else:
            q = importlib.import_module(self.CG_SHARE_MODULE).CG_SHARE_REALISED[self.CG_PL_DEF][
                int(getattr(self, "MODEL_SEED", 1))][self._cg_fold()]
            veto = np.zeros(len(m), dtype=bool)
            n = 0
            for i in np.flatnonzero(start):
                h = hashlib.sha256(f"cg|{self.CG_PL_DEF}|{self.CG_PL_SEED}|{self.curr_pair}|{dates.iloc[i].isoformat()}".encode()).digest()
                if int.from_bytes(h[:8], "big") / 2.0 ** 64 < q:
                    veto |= m & (run_id == run_id[i])
                    n += 1
            rec = {"event": "placebo", "pair": self.curr_pair, "q": q, "runs": int(start.sum()), "runs_removed": n,
                   "removed_bars": int(veto.sum())}
        self._cg_log(rec)
        m &= ~veto
        if getattr(self, "_st_tags", None) is not None:
            self._st_tags = self._st_tags.copy()
            self._st_tags[veto] = ""
        return pd.Series(m, index=dataframe.index)
