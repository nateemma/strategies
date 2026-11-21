"""A precomputed per-entry STAKE WEIGHT on the width book (feature 062, research/xsel/preregistration.json).

research/xsel/build.py writes a table (pair, date = signal bar, weight) per arm; this mixin tags each width-book
signal row ':w<weight>' from it (no row -> 1) and scales the stake by that weight. Entries are untouched; exits
read the family prefix only. WEIGHT_TABLE "" means every weight is 1 (instrument arm). Placed FIRST in the bases.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

_TABLES: dict = {}
_TAG = re.compile(r":w([0-9.]+)$")


def load_weights(path: str) -> dict:
    """{pair: Series(weight, index=signal bar)} from a feather table (pair, date, weight), cached."""
    if path not in _TABLES:
        t = pd.read_feather(path)
        t["date"] = pd.to_datetime(t["date"], utc=True)
        _TABLES[path] = {p: pd.Series(g["weight"].to_numpy(float), index=pd.DatetimeIndex(g["date"]))
                         for p, g in t.groupby("pair")}
    return _TABLES[path]


def tag_weight(tag) -> float:
    m = _TAG.search(str(tag or ""))
    return float(m.group(1)) if m else 1.0


class WeightSizerMixin:
    WEIGHT_TABLE = ""               # feather path relative to the strategies dir; "" -> all weights 1
    MODEL_KEY_IGNORED = ("WEIGHT_TABLE",)
    MODEL_KEY_METHODS_IGNORED = ("entry_weights",)

    def entry_weights(self, dataframe) -> np.ndarray:
        n = len(dataframe)
        if not self.WEIGHT_TABLE:
            return np.ones(n)
        p = Path(self.WEIGHT_TABLE)
        p = p if p.is_absolute() else Path(__file__).resolve().parents[1] / p
        s = load_weights(str(p)).get(str(getattr(self, "curr_pair", "")))
        if s is None:
            return np.ones(n)
        v = s.reindex(pd.DatetimeIndex(pd.to_datetime(dataframe["date"], utc=True))).to_numpy(float)
        return np.where(np.isnan(v), 1.0, v)

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        tags = self._st_tags
        if mask is None or tags is None:
            raise ValueError(f"{type(self).__name__}: the weight sizer needs the width book's tagged mask")
        m = np.asarray(mask, dtype=bool)
        w = self.entry_weights(dataframe)
        tags = tags.copy()
        tags[m] = [f"{t}:w{x:.4f}" for t, x in zip(tags[m], w[m])]
        self._st_tags = tags
        return mask

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        stake = super().custom_stake_amount(
            pair, current_time, current_rate, proposed_stake * tag_weight(entry_tag),
            min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        return min(stake, max_stake)
