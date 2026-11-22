"""The COMBINED score sizer (feature 068, research/wsizer/preregistration_combo.json).

Stacks a second table flag on 061's ScoreSizerMixin: flag A is ScoreSizerMixin's own (SCORE_TABLE /
SCORE_THRESHOLDS, suffix :hi/:lo/:na), flag B comes from SCORE2_TABLE / SCORE2_THRESHOLDS (suffix |g_hi / |g_lo /
|g_na, appended after A's). Stake weight = wA x wB, each 061's capital-neutral weight at SCORE_SHARE, so the mean
weight is 1 when the flags are independent. Entries are untouched. Placed FIRST in the bases.
"""

import numpy as np
import pandas as pd

from _score_filter import load_scores
from _score_sizer import ScoreSizerMixin

_B = ("|g_hi", "|g_lo", "|g_na")


class ComboSizerMixin(ScoreSizerMixin):
    SCORE2_TABLE = ""
    SCORE2_THRESHOLDS: dict = {}
    MODEL_KEY_IGNORED = (*ScoreSizerMixin.MODEL_KEY_IGNORED, "SCORE2_TABLE", "SCORE2_THRESHOLDS")
    MODEL_KEY_METHODS_IGNORED = (*ScoreSizerMixin.MODEL_KEY_METHODS_IGNORED, "score2_flag")

    def score2_flag(self, dataframe) -> np.ndarray:
        from pathlib import Path

        key = getattr(self, "MODEL_TRAIN_TIMERANGE", None)
        if key not in self.SCORE2_THRESHOLDS:
            raise KeyError(f"{type(self).__name__}: no SCORE2_THRESHOLDS entry for {key!r}")
        p = Path(self.SCORE2_TABLE)
        p = p if p.is_absolute() else Path(__file__).resolve().parents[1] / p
        s = load_scores(str(p)).get(str(getattr(self, "curr_pair", "")))
        if s is None:
            return np.full(len(dataframe), np.nan)
        v = s.reindex(pd.DatetimeIndex(pd.to_datetime(dataframe["date"], utc=True))).to_numpy(float)
        return np.where(np.isnan(v), np.nan, (v >= float(self.SCORE2_THRESHOLDS[key])).astype(float))

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        m = np.asarray(mask, dtype=bool)
        f = self.score2_flag(dataframe)
        tags = self._st_tags.copy()
        for sel, suf in zip((m & (f == 1.0), m & (f == 0.0), m & np.isnan(f)), _B):
            tags[sel] = [f"{t}{suf}" for t in tags[sel]]
        self._st_tags = tags
        return mask

    def stake_weight(self, entry_tag) -> float:
        t = str(entry_tag or "")
        a, sep, b = t.rpartition("|g_")
        if not sep:                                   # no B flag (not a combo-tagged entry)
            return super().stake_weight(t)
        return super().stake_weight(a) * super().stake_weight(f":{b}")
