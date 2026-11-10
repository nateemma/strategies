"""The volatility-burst SIZER on the width book (feature 046, research/burst_sizer/).

045 found that a width-book entry whose signal bar is in a DYMI volatility burst (dymi_period < 14: the
dynamic period drops from 14 to 7/5 when 5-bar volatility jumps) earns more per trade in every era. This
mixin stakes those entries up and the rest down, capital-neutral at the burst share s:

  stake = proposed * w / (s * w_burst + (1 - s) * w_calm),  w = w_burst on ":burst" else w_calm

BURST_WEIGHTS (2, 1) -> 2/(1+s) and 1/(1+s). s = BURST_SHARES[MODEL_TRAIN_TIMERANGE] (the previous fold's
burst share, resolved like WidthBookMixin's WIDTH_CUTS). Entries are untouched: the mixin only appends
":burst" / ":calm" to the width book's signal-row tags (after any ":agree" / ":disagree").

Placed FIRST in the bases. Stacked on WidthSizerMixin (cs_free), stake_weight composes with the parent's and
WidthSizerMixin's custom_stake_amount applies the product once; alone, this mixin's custom_stake_amount
applies it. BURST_SOURCE "placebo" replaces the flag with a seeded hash of (pair, bar) below s.
"""

import numpy as np
import pandas as pd

from _width_sizer import WidthSizerMixin  # NNNC/ is on sys.path for every NNNC class

_SUFFIXES = (":burst", ":calm")
_M64 = (1 << 64) - 1


def _splitmix64(x: np.ndarray) -> np.ndarray:
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(_M64)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(_M64)
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(_M64)
    return x ^ (x >> np.uint64(31))


def placebo_u(pair: str, ts_s: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic U[0,1) per (pair, bar): no process, wallet or order dependence."""
    h = 1469598103934665603
    for ch in f"{pair}|{seed}".encode():
        h = ((h ^ ch) * 1099511628211) & _M64
    with np.errstate(over="ignore"):
        x = _splitmix64(np.asarray(ts_s, dtype=np.int64).view(np.uint64) ^ np.uint64(h))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def burst_weights(share: float, weights=(2.0, 1.0)) -> tuple:
    wb, wc = (float(w) for w in weights)
    den = share * wb + (1.0 - share) * wc
    return wb / den, wc / den


def strip_burst(tag) -> str:
    t = "" if tag is None else str(tag)
    for s in _SUFFIXES:
        if t.endswith(s):
            return t[: -len(s)]
    return t


class BurstSizerMixin:
    #: MODEL_TRAIN_TIMERANGE -> burst share s of the previous fold's width-book trades
    BURST_SHARES: dict = {}
    BURST_WEIGHTS = (2.0, 1.0)
    BURST_SOURCE = "dymi"           # "dymi" | "placebo"
    BURST_PERIOD = 14
    BURST_PLACEBO_SEED = 46
    MODEL_KEY_IGNORED = ("BURST_SHARES", "BURST_WEIGHTS", "BURST_SOURCE", "BURST_PERIOD", "BURST_PLACEBO_SEED")
    MODEL_KEY_METHODS_IGNORED = ("stake_weight", "burst_flag", "burst_share")

    def burst_share(self) -> float:
        key = getattr(self, "MODEL_TRAIN_TIMERANGE", None)
        if key not in self.BURST_SHARES:
            raise KeyError(f"{type(self).__name__}: no BURST_SHARES entry for {key!r}")
        return float(self.BURST_SHARES[key])

    def burst_flag(self, dataframe) -> np.ndarray:
        if self.BURST_SOURCE == "placebo":
            ts = ((dataframe["date"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
            return placebo_u(str(getattr(self, "curr_pair", "")), ts, self.BURST_PLACEBO_SEED) < self.burst_share()
        if self.BURST_SOURCE != "dymi":
            raise ValueError(f"BURST_SOURCE {self.BURST_SOURCE!r}")
        p = dataframe["dymi_period"].to_numpy(float)
        return np.nan_to_num(p, nan=float(self.BURST_PERIOD)) < self.BURST_PERIOD   # NaN -> calm

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        tags = self._st_tags
        if mask is None or tags is None:
            raise ValueError(f"{type(self).__name__}: the burst sizer needs the width book's tagged mask")
        m = np.asarray(mask, dtype=bool)
        b = self.burst_flag(dataframe)
        tags = tags.copy()
        tags[m & b] = [f"{t}:burst" for t in tags[m & b]]
        tags[m & ~b] = [f"{t}:calm" for t in tags[m & ~b]]
        self._st_tags = tags
        return mask

    def stake_weight(self, entry_tag) -> float:
        wb, wc = burst_weights(self.burst_share(), self.BURST_WEIGHTS)
        w = wb if str(entry_tag or "").endswith(":burst") else wc
        parent = getattr(super(), "stake_weight", None)
        return w * (parent(strip_burst(entry_tag)) if parent is not None else 1.0)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        if isinstance(self, WidthSizerMixin):   # its custom_stake_amount calls our composed stake_weight
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake, min_stake,
                                               max_stake, leverage, entry_tag, side, **kwargs)
        stake = super().custom_stake_amount(
            pair, current_time, current_rate, proposed_stake * self.stake_weight(entry_tag),
            min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        return min(stake, max_stake)
