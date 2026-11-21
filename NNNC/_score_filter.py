"""The range-hit SCORE FILTER on the width book (feature 060, research/wfilter/preregistration.json).

059 found that a tree's forecast of `range_hit_h8` (price reaches a vol-scaled range within 8 bars), used to keep
the top half of width-book entries, added +73 bp per trade late on raw8_xa inputs. This mixin vetoes a width-book
entry whose signal-bar score is below the fold's causal threshold:

  keep = score(pair, signal bar) >= SCORE_THRESHOLDS[MODEL_TRAIN_TIMERANGE]    (no score -> kept)

Scores come from a precomputed table (research/wfilter/scores.py: per fold, a model fitted on bars before the
fold's test window scores every bar of it). SCORE_SOURCE "none" leaves the mask unchanged (instrument arm, must
equal the unfiltered book); "placebo" keeps iff a seeded hash of (pair, bar) < SCORE_PLACEBO_SHARE. Vetoed rows
lose their entry tag too, so the frame equals the unfiltered book's except on vetoed signal rows.
Placed FIRST in the bases (before the width book).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas import Series

from _burst_sizer import placebo_u  # NNNC/ is on sys.path for every NNNC class

_TABLES: dict = {}


def load_scores(path: str) -> dict:
    """{pair: Series(score, index=bar open date)} from a feather table (pair, date, fold_id, score), cached."""
    if path not in _TABLES:
        t = pd.read_feather(path)
        t["date"] = pd.to_datetime(t["date"], utc=True)
        _TABLES[path] = {p: pd.Series(g["score"].to_numpy(float), index=pd.DatetimeIndex(g["date"]))
                         for p, g in t.groupby("pair")}
    return _TABLES[path]


class ScoreFilterMixin:
    SCORE_SOURCE = "table"          # "table" | "placebo" | "none"
    SCORE_TABLE = ""                # path of the feather table (absolute, or relative to the strategies dir)
    SCORE_THRESHOLDS: dict = {}     # MODEL_TRAIN_TIMERANGE -> threshold
    SCORE_PLACEBO_SHARE = 0.5
    SCORE_PLACEBO_SEED = 601
    MODEL_KEY_IGNORED = ("SCORE_SOURCE", "SCORE_TABLE", "SCORE_THRESHOLDS", "SCORE_PLACEBO_SHARE",
                         "SCORE_PLACEBO_SEED")
    MODEL_KEY_METHODS_IGNORED = ("score_keep",)

    def _table_path(self) -> str:
        p = Path(self.SCORE_TABLE)
        return str(p if p.is_absolute() else Path(__file__).resolve().parents[1] / p)

    def score_keep(self, dataframe) -> np.ndarray:
        n = len(dataframe)
        if self.SCORE_SOURCE == "none":
            return np.ones(n, dtype=bool)
        pair = str(getattr(self, "curr_pair", ""))
        if self.SCORE_SOURCE == "placebo":
            ts = ((dataframe["date"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
            return placebo_u(pair, ts, self.SCORE_PLACEBO_SEED) < self.SCORE_PLACEBO_SHARE
        if self.SCORE_SOURCE != "table":
            raise ValueError(f"SCORE_SOURCE {self.SCORE_SOURCE!r}")
        key = getattr(self, "MODEL_TRAIN_TIMERANGE", None)
        if key not in self.SCORE_THRESHOLDS:
            raise KeyError(f"{type(self).__name__}: no SCORE_THRESHOLDS entry for {key!r}")
        s = load_scores(self._table_path()).get(pair)
        if s is None:
            return np.ones(n, dtype=bool)
        v = s.reindex(pd.DatetimeIndex(pd.to_datetime(dataframe["date"], utc=True))).to_numpy(float)
        return ~(v < float(self.SCORE_THRESHOLDS[key]))            # NaN (no score) -> kept

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        tags = self._st_tags
        if mask is None or tags is None:
            raise ValueError(f"{type(self).__name__}: the score filter needs the width book's tagged mask")
        m = np.asarray(mask, dtype=bool)
        veto = m & ~self.score_keep(dataframe)
        if veto.any():
            tags = tags.copy()
            tags[veto] = ""
            self._st_tags = tags
        return Series(m & ~veto, index=dataframe.index)
