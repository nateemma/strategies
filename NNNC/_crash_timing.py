# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Crash-entry timing (research/kraken_timing/preregistration.json). 079/080: crash entries are the book's edge, the late
pile-on entries are the best, and the big grace-backstop losses are mostly the first entries into a crash. This mixin
treats the start of a crash differently from the rest of it; every other rule is the book's own.

  Episode   a run of 079's A1-flagged signal bars (research/kraken_crash/flags_A1.json); it starts at a flagged bar with
            no flagged bar in the CT_GAP_H hours before it. Signal bar = entry candle - 15 minutes.
  D         CT_DELAY_H > 0: entry-signal bars in the first CT_DELAY_H hours of an episode are removed
            (get_entry_conditions); a signal still on afterwards can enter (a delay, not a skip).
  E         CT_EARLY_H > 0: a trade whose signal bar is in the first CT_EARLY_H hours of an episode gets the grace backstop
            CT_LEVEL instead of the book's (custom_stoploss at the fill); grace hours and later stops unchanged.
  CT_PL     placebo "D": the first CT_DELAY_H hours of a whole signal run are removed iff
                sha256('ct|D|seed|pair|ISO run start') < q;
            placebo "E": a trade gets CT_LEVEL iff sha256('ct|E|seed|pair|ISO open') < q;
            q = CT_SHARE_MODULE.CT_SHARE[mode][model seed][fold] (research/kraken_timing/timing.py plans).
Decisions are logged to research/kraken_timing/sidecar/<class>.jsonl. Backtests only; dry/live would need live flags.
"""
import hashlib
import importlib
import json
import os
import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[1]
FLAGS = Path(os.environ.get("FT_CRASH_FLAGS") or STRAT / "research" / "kraken_crash" / "flags_A1.json")   # override: 082 amendment 5 (f15)
SIDECAR = STRAT / "research" / "kraken_timing" / "sidecar"
_STARTED: set = set()
_EP: dict = {}


def episode_starts(gap_h: float = 2.0):
    """(sorted flagged bars, sorted episode starts) as UTC DatetimeIndex"""
    if gap_h not in _EP:
        s = pd.DatetimeIndex(sorted(pd.to_datetime(json.loads(FLAGS.read_text())["flagged"], utc=True)))
        d = s.to_series().diff()
        _EP[gap_h] = (s, s[(d.isna() | (d > pd.Timedelta(hours=gap_h))).to_numpy()])
    return _EP[gap_h]


def episode_age_h(sig, gap_h: float = 2.0) -> np.ndarray:
    """hours since the episode start for flagged signal bars, NaN for unflagged ones"""
    fl, st = episode_starts(gap_h)
    sig = pd.DatetimeIndex(pd.to_datetime(sig, utc=True))
    i = st.searchsorted(sig, side="right") - 1
    age = (sig - st[np.clip(i, 0, None)]).total_seconds().to_numpy() / 3600.0
    return np.where(sig.isin(fl) & (i >= 0), age, np.nan)


class CrashTimingMixin:
    CT_DELAY_H = 0.0
    CT_EARLY_H = 0.0
    CT_LEVEL = -0.15
    CT_GAP_H = 2.0
    CT_PL = None
    CT_PL_SEED = None
    CT_SHARE_MODULE = "NNNC_CS_ARO_KN_G03_CT_SHARE"
    MODEL_KEY_IGNORED = ("CT_DELAY_H", "CT_EARLY_H", "CT_LEVEL", "CT_GAP_H", "CT_PL", "CT_PL_SEED", "CT_SHARE_MODULE")
    MODEL_KEY_METHODS_IGNORED = ("get_entry_conditions", "custom_stoploss", "_ct_log", "_ct_fold", "_ct_q", "_ct_u",
                                 "_ct_bt")

    def _ct_log(self, rec: dict) -> None:
        SIDECAR.mkdir(parents=True, exist_ok=True)
        f = SIDECAR / f"{type(self).__name__}.jsonl"
        mode = "a" if f in _STARTED else "w"
        _STARTED.add(f)
        with f.open(mode) as fh:
            fh.write(json.dumps(rec) + "\n")

    def _ct_fold(self) -> str:
        m = re.search(r"_(f\d{2})(?:_|$)", type(self).__name__)
        if not m:
            raise ValueError(f"{type(self).__name__}: no fold id in the class name")
        return m.group(1)

    def _ct_q(self) -> float:
        return importlib.import_module(self.CT_SHARE_MODULE).CT_SHARE[self.CT_PL][
            int(getattr(self, "MODEL_SEED", 1))][self._ct_fold()]

    def _ct_u(self, pair, when) -> float:
        h = hashlib.sha256(f"ct|{self.CT_PL}|{self.CT_PL_SEED}|{pair}|{when.isoformat()}".encode()).digest()
        return int.from_bytes(h[:8], "big") / 2.0 ** 64

    def _ct_bt(self) -> bool:
        return self.dp.runmode.value == "backtest"

    # ---- D: delay -------------------------------------------------------------------------------------------------
    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        if not self._ct_bt() or not (self.CT_PL == "D" or (self.CT_PL is None and self.CT_DELAY_H > 0)):
            return mask
        m = np.asarray(mask, dtype=bool).copy()
        dates = pd.to_datetime(dataframe["date"], utc=True)
        if self.CT_PL is None:
            age = episode_age_h(dates, self.CT_GAP_H)
            veto = m & (age < self.CT_DELAY_H)  # NaN (unflagged) compares False
            ev = "delay"
        else:
            start = m & ~np.r_[False, m[:-1]]
            run_id = np.cumsum(start)
            q = self._ct_q()
            veto = np.zeros(len(m), dtype=bool)
            dv = dates.to_numpy()
            for i in np.flatnonzero(start):
                if self._ct_u(self.curr_pair, dates.iloc[i]) < q:
                    veto |= m & (run_id == run_id[i]) & (dv < dv[i] + np.timedelta64(int(self.CT_DELAY_H * 3600), "s"))
            ev = "placebo_D"
        self._ct_log({"event": ev, "pair": self.curr_pair, "signal_bars": int(m.sum()), "removed_bars": int(veto.sum()),
                      "removed": [d.strftime("%Y-%m-%dT%H:%M") for d in dates[veto]]})
        m &= ~veto
        if getattr(self, "_st_tags", None) is not None:
            self._st_tags = self._st_tags.copy()
            self._st_tags[veto] = ""
        return pd.Series(m, index=dataframe.index)

    # ---- E: early-crash backstop ----------------------------------------------------------------------------------
    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        r = super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        if not after_fill or not self._ct_bt() or not (self.CT_PL == "E" or (self.CT_PL is None and self.CT_EARLY_H > 0)):
            return r
        opened = trade.open_date_utc
        if self.CT_PL == "E":
            sel = self._ct_u(pair, opened) < self._ct_q()
        else:
            sig = pd.Timestamp(opened).floor("15min") - timedelta(minutes=15)
            sel = bool(episode_age_h([sig], self.CT_GAP_H)[0] < self.CT_EARLY_H)
        if not sel:
            return r
        out = max(r, self.CT_LEVEL)
        self._ct_log({"event": "tight", "pair": pair, "open": opened.isoformat(), "book": r, "out": out})
        return out
