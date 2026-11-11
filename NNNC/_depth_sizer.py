"""The market-depth SIZER on the width book (feature 054, research/depth_sizer/).

053 found that width-book entries opened while market-wide order-book depth is thin (D3 = median across the
alts of log(+-1% notional / its trailing 7-day median) < DEPTH_CUT) earn more per trade in both 2023-26 halves.
This mixin stakes "thin" entries up and the rest down, capital-neutral at the thin share s:

  stake = proposed * w / (s * w_thin + (1 - s) * w_deep),  w = w_thin on ":thin" else w_deep

DEPTH_WITH_BURST: the same, jointly with BurstSizerMixin's flag (placed after this mixin in the bases):
  stake = proposed * wd * wb / E[wd * wb], E from DEPTH_JOINT[key] = (s_d, s_b, s_bd) of earlier folds.

DEPTH_SHARE_FILE (054 amendment 2): a date-indexed file of trailing shares (columns s_d, s_b, s_bd, value at
each bar close T from entries opened before T); when set it replaces the per-fold tables, and the share used for
an entry is the one at its entry time (custom_stake_amount's current_time; the placebo uses the bar's T).

The feature is read from DEPTH_FEATURE (a date-indexed file of market-wide values; backtest only -- there is no
live source yet). A signal row dated t is decided at its close, T = t + 15 min, and uses the value at T (built
from snapshots at or before T). Missing -> ":deep". DEPTH_SOURCE "placebo" replaces the flag with a seeded hash
of the BAR only (market-wide like the feature) below s. Entries are untouched: only ":thin" / ":deep" tag
suffixes are appended.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from _burst_sizer import BurstSizerMixin, placebo_u, strip_burst
from _width_sizer import WidthSizerMixin

_SUFFIXES = (":thin", ":deep")
_CACHE: dict = {}


def strip_depth(tag) -> str:
    t = "" if tag is None else str(tag)
    for s in _SUFFIXES:
        if t.endswith(s):
            return t[: -len(s)]
    return t


def depth_series(path: str, column: str) -> pd.Series:
    key = (str(path), column)
    if key not in _CACHE:
        f = pd.read_feather(path, columns=["date", column])
        idx = pd.DatetimeIndex(pd.to_datetime(f["date"], utc=True)).as_unit("ns")
        _CACHE[key] = pd.Series(f[column].to_numpy(float), index=idx)
    return _CACHE[key]


class DepthSizerMixin:
    DEPTH_FEATURE: str = ""
    DEPTH_COLUMN = "D3_mkt"
    DEPTH_CUT = float(np.log(0.7))
    #: MODEL_TRAIN_TIMERANGE -> thin share s of earlier folds' width-book trades
    DEPTH_SHARES: dict = {}
    #: MODEL_TRAIN_TIMERANGE -> (s_d, s_b, s_bd), used when DEPTH_WITH_BURST
    DEPTH_JOINT: dict = {}
    #: optional date-indexed trailing shares (s_d, s_b, s_bd); overrides DEPTH_SHARES / DEPTH_JOINT
    DEPTH_SHARE_FILE: str = ""
    DEPTH_WEIGHTS = (2.0, 1.0)
    DEPTH_WITH_BURST = False
    DEPTH_SOURCE = "file"           # "file" | "placebo"
    DEPTH_PLACEBO_SEED = 54
    BAR = pd.Timedelta(minutes=15)
    MODEL_KEY_IGNORED = ("DEPTH_FEATURE", "DEPTH_COLUMN", "DEPTH_CUT", "DEPTH_SHARES", "DEPTH_JOINT",
                         "DEPTH_WEIGHTS", "DEPTH_WITH_BURST", "DEPTH_SOURCE", "DEPTH_PLACEBO_SEED", "BAR",
                         "DEPTH_SHARE_FILE")
    MODEL_KEY_METHODS_IGNORED = ("stake_weight", "depth_flag", "depth_share", "_depth_key", "_shares_at",
                                 "custom_stake_amount")

    def _shares_at(self, T) -> np.ndarray:
        """(n, 3) trailing (s_d, s_b, s_bd) at times T: the last row at or before each T."""
        key = (str(self.DEPTH_SHARE_FILE), "_shares")
        if key not in _CACHE:
            f = pd.read_feather(self.DEPTH_SHARE_FILE)
            idx = pd.DatetimeIndex(pd.to_datetime(f["date"], utc=True)).as_unit("ns")
            _CACHE[key] = (idx, f[["s_d", "s_b", "s_bd"]].to_numpy(float))
        idx, v = _CACHE[key]
        T = pd.DatetimeIndex(pd.to_datetime(T, utc=True)).as_unit("ns")
        pos = idx.searchsorted(T, side="right") - 1
        if (pos < 0).any():
            raise KeyError(f"{type(self).__name__}: no trailing share before {T[pos < 0][0]}")
        return v[pos]

    def _current(self):
        """(s_d, s_b, s_bd) for the entry being sized."""
        if self.DEPTH_SHARE_FILE:
            t = getattr(self, "_depth_time", None)
            if t is None:
                raise ValueError(f"{type(self).__name__}: DEPTH_SHARE_FILE needs the entry time (custom_stake_amount)")
            return tuple(self._shares_at([t])[0])
        if self.DEPTH_WITH_BURST:
            return tuple(float(x) for x in self._depth_key(self.DEPTH_JOINT))
        return (float(self._depth_key(self.DEPTH_SHARES)), np.nan, np.nan)

    def _depth_key(self, table: dict):
        key = getattr(self, "MODEL_TRAIN_TIMERANGE", None)
        if key not in table:
            raise KeyError(f"{type(self).__name__}: no depth share entry for {key!r}")
        return table[key]

    def depth_share(self) -> float:
        return float(self._current()[0])

    def depth_flag(self, dataframe) -> np.ndarray:
        T = pd.DatetimeIndex(pd.to_datetime(dataframe["date"], utc=True)).as_unit("ns") + self.BAR
        if self.DEPTH_SOURCE == "placebo":
            ts = ((T - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
            s = self._shares_at(T)[:, 0] if self.DEPTH_SHARE_FILE else self.depth_share()
            return placebo_u("", ts, self.DEPTH_PLACEBO_SEED) < s
        if self.DEPTH_SOURCE != "file":
            raise ValueError(f"DEPTH_SOURCE {self.DEPTH_SOURCE!r}")
        if not self.DEPTH_FEATURE or not Path(self.DEPTH_FEATURE).is_file():
            raise FileNotFoundError(f"{type(self).__name__}: DEPTH_FEATURE {self.DEPTH_FEATURE!r} not found")
        x = depth_series(self.DEPTH_FEATURE, self.DEPTH_COLUMN).reindex(T).to_numpy(float)
        return np.nan_to_num(x, nan=np.inf) < self.DEPTH_CUT                           # missing -> deep

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)
        tags = self._st_tags
        if mask is None or tags is None:
            raise ValueError(f"{type(self).__name__}: the depth sizer needs the width book's tagged mask")
        m = np.asarray(mask, dtype=bool)
        d = self.depth_flag(dataframe)
        tags = tags.copy()
        tags[m & d] = [f"{t}:thin" for t in tags[m & d]]
        tags[m & ~d] = [f"{t}:deep" for t in tags[m & ~d]]
        self._st_tags = tags
        return mask

    def stake_weight(self, entry_tag) -> float:
        wt, wl = (float(w) for w in self.DEPTH_WEIGHTS)
        thin = str(entry_tag or "").endswith(":thin")
        inner = strip_depth(entry_tag)
        if self.DEPTH_WITH_BURST:
            if not isinstance(self, BurstSizerMixin):
                raise TypeError(f"{type(self).__name__}: DEPTH_WITH_BURST needs BurstSizerMixin in the bases")
            sd, sb, sbd = (float(v) for v in self._current())
            bh, bl = (float(w) for w in self.BURST_WEIGHTS)
            e = (sbd * wt * bh + (sd - sbd) * wt * bl + (sb - sbd) * wl * bh + (1 - sd - sb + sbd) * wl * bl)
            wb = bh if inner.endswith(":burst") else bl
            return (wt if thin else wl) * wb / e
        s = self.depth_share()
        w = (wt if thin else wl) / (s * wt + (1.0 - s) * wl)
        parent = getattr(super(), "stake_weight", None)
        return w * (parent(inner) if parent is not None else 1.0)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        self._depth_time = current_time
        if isinstance(self, (BurstSizerMixin, WidthSizerMixin)):   # they apply our composed stake_weight once
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake, min_stake,
                                               max_stake, leverage, entry_tag, side, **kwargs)
        stake = super().custom_stake_amount(
            pair, current_time, current_rate, proposed_stake * self.stake_weight(entry_tag),
            min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        return min(stake, max_stake)


__all__ = ["DepthSizerMixin", "strip_depth", "strip_burst"]
