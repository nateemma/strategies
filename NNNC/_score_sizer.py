"""The range-hit SCORE SIZER on the width book (feature 061, research/wsizer/preregistration.json).

060's veto (NNNC/_score_filter.py) improved net per stake-hour in both halves but shrank the profitable early
book. This mixin keeps every entry and moves stake instead, capital-neutral at the nominal high share s:

  hi = score(pair, signal bar) >= SCORE_THRESHOLDS[MODEL_TRAIN_TIMERANGE]          (060's thresholds, unchanged)
  stake = proposed * w / (s * w_hi + (1 - s) * w_lo),  w = w_hi on ":hi", w_lo on ":lo", 1 on ":na" (no score)

SCORE_WEIGHTS (2, 1) at s = 0.5 -> x1.333 / x0.667 (the threshold is the previous fold's median, so 0.5 is its
causal share). SCORE_SOURCE "placebo" sets hi iff a seeded hash of (pair, signal DAY) < s: day blocks, so the
placebo's flag persists across a day's signals like the score does. Entries are untouched: the mixin only appends
":hi" / ":lo" / ":na" to the width book's signal-row tags. Placed FIRST in the bases.
"""

import numpy as np
import pandas as pd

from _burst_sizer import placebo_u  # NNNC/ is on sys.path for every NNNC class
from _score_filter import load_scores

_SUFFIXES = (":hi", ":lo", ":na")


def strip_score(tag) -> str:
    t = "" if tag is None else str(tag)
    for s in _SUFFIXES:
        if t.endswith(s):
            return t[: -len(s)]
    return t


class ScoreSizerMixin:
    SCORE_SOURCE = "table"          # "table" | "placebo"
    SCORE_TABLE = ""                # feather (pair, date, fold_id, score), relative to the strategies dir
    SCORE_THRESHOLDS: dict = {}     # MODEL_TRAIN_TIMERANGE -> threshold
    SCORE_SHARE = 0.5
    SCORE_WEIGHTS = (2.0, 1.0)
    SCORE_PLACEBO_SEED = 611
    MODEL_KEY_IGNORED = ("SCORE_SOURCE", "SCORE_TABLE", "SCORE_THRESHOLDS", "SCORE_SHARE", "SCORE_WEIGHTS",
                         "SCORE_PLACEBO_SEED")
    MODEL_KEY_METHODS_IGNORED = ("score_flag", "stake_weight")

    def _table_path(self) -> str:
        from pathlib import Path

        p = Path(self.SCORE_TABLE)
        return str(p if p.is_absolute() else Path(__file__).resolve().parents[1] / p)

    def score_flag(self, dataframe) -> np.ndarray:
        """1.0 = hi, 0.0 = lo, NaN = no score"""
        n = len(dataframe)
        pair = str(getattr(self, "curr_pair", ""))
        if self.SCORE_SOURCE == "placebo":
            day = (pd.to_datetime(dataframe["date"], utc=True).dt.floor("D") - pd.Timestamp(0, tz="UTC"))
            ts = (day // pd.Timedelta(seconds=1)).to_numpy(np.int64)
            return (placebo_u(pair, ts, self.SCORE_PLACEBO_SEED) < self.SCORE_SHARE).astype(float)
        if self.SCORE_SOURCE != "table":
            raise ValueError(f"SCORE_SOURCE {self.SCORE_SOURCE!r}")
        key = getattr(self, "MODEL_TRAIN_TIMERANGE", None)
        if key not in self.SCORE_THRESHOLDS:
            raise KeyError(f"{type(self).__name__}: no SCORE_THRESHOLDS entry for {key!r}")
        s = load_scores(self._table_path()).get(pair)
        if s is None:
            return np.full(n, np.nan)
        v = s.reindex(pd.DatetimeIndex(pd.to_datetime(dataframe["date"], utc=True))).to_numpy(float)
        return np.where(np.isnan(v), np.nan, (v >= float(self.SCORE_THRESHOLDS[key])).astype(float))

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        tags = self._st_tags
        if mask is None or tags is None:
            raise ValueError(f"{type(self).__name__}: the score sizer needs the width book's tagged mask")
        m = np.asarray(mask, dtype=bool)
        f = self.score_flag(dataframe)
        tags = tags.copy()
        for sel, suf in ((m & (f == 1.0), ":hi"), (m & (f == 0.0), ":lo"), (m & np.isnan(f), ":na")):
            tags[sel] = [f"{t}{suf}" for t in tags[sel]]
        self._st_tags = tags
        return mask

    def stake_weight(self, entry_tag) -> float:
        t = str(entry_tag or "")
        if t.endswith(":na"):
            return 1.0
        wh, wl = (float(w) for w in self.SCORE_WEIGHTS)
        s = float(self.SCORE_SHARE)
        return (wh if t.endswith(":hi") else wl) / (s * wh + (1.0 - s) * wl)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        stake = super().custom_stake_amount(
            pair, current_time, current_rate, proposed_stake * self.stake_weight(entry_tag),
            min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        return min(stake, max_stake)
