"""Capital-neutral ATR% stake tilt (feature 056i, research/atr_sizer/preregistration.json).

stake = proposed x ATR_WEIGHTS[0] when the signal bar's atr_pct_roll (20-bar mean of ATR(14)/close) is above
ATR_CUTS[MODEL_TRAIN_TIMERANGE], else x ATR_WEIGHTS[1]. The cut is the median over the fold's training
candidates, so the 1.5 / 0.5 default is capital-neutral at the training share. A fold with no cut stakes x 1 (with a warning if its dates are not listed).
ATR_SOURCE "placebo" replaces the flag with a seeded hash of (pair, bar) below ATR_PLACEBO_SHARE. Post-model only:
nothing here shapes the weights, so the model key is unchanged.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import talib.abstract as ta

sys.path.append(str(Path(__file__).resolve().parents[1] / "NNNC"))
from _burst_sizer import placebo_u  # noqa: E402

log = logging.getLogger(__name__)
TAIL = 1200


def atr_pct_roll_last(df: pd.DataFrame) -> float:
    d = df.iloc[-TAIL:]
    atr = ta.ATR(d, timeperiod=14) / d["close"].astype(float)
    return float(atr.rolling(20).mean().iloc[-1])


def bb_width_last(df: pd.DataFrame) -> float:
    """056o: 4 x std(close, 20, ddof=1) / mean(close, 20) at the last row (research/atr_sizer/bbw.py definition)."""
    c = df["close"].astype(float).iloc[-20:]
    return float(4 * c.std() / c.mean())


#: 056q: volreg is built from the pair feathers exactly as the offline screen (research/book_gates/screen_volreg.py)
VOLREG_DATA_START = "2022-01-01"


def volreg_series(datadir, pairs) -> pd.Series:
    """utils.RegimeState.volreg on the whitelist's 15m feathers (causal; looked up at the signal bar)."""
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from utils import RegimeState as RS

    frames = {}
    for p in pairs:
        f = pd.read_feather(Path(datadir) / f"{p.split('/')[0]}_USDT-15m.feather")
        frames[p] = f[f["date"] >= pd.Timestamp(VOLREG_DATA_START, tz="UTC")].reset_index(drop=True)
    return RS.volreg(frames).sort_index()


class AtrSizerMixin:
    #: MODEL_TRAIN_TIMERANGE -> atr_pct_roll cut (None = no tilt for that fold)
    ATR_CUTS: dict = {}
    ATR_WEIGHTS = (1.5, 0.5)
    ATR_SOURCE = "atr"               # "atr" | "bbw" (056o: bb_width vs the cut) | "both" (056p) | "placebo"
    #                                  | "bbw_volreg" (056q: bbw AND volreg >= VOLREG_CUT) | "bbw_placebo" (bbw AND hash >= share)
    VOLREG_CUT = 1.033196702052918
    #: 056t up-size on kept entries: None | "count" (>= CASCADE_K distinct pairs closed at a loss earlier this UTC day)
    #: | "placebo" (seeded hash < CASCADE_PLACEBO_SHARE); hit -> stake x CASCADE_W
    CASCADE_SOURCE: str | None = None
    CASCADE_K = 3
    CASCADE_W = 2.0
    CASCADE_PLACEBO_SHARE = 0.23
    CASCADE_PLACEBO_SEED = 601
    #: 056p "both": MODEL_TRAIN_TIMERANGE -> bb_width cut; hi needs atr_pct_roll > ATR_CUTS AND bb_width > BW_CUTS
    BW_CUTS: dict = {}
    ATR_PLACEBO_SEED = 56
    ATR_PLACEBO_SHARE = 0.5
    #: 056l second tilt on kept entries: None | "table" (R_TABLE hi flag at the signal bar) | "placebo" (seeded hash)
    R_SOURCE: str | None = None
    R_TABLE: str = ""
    R_WEIGHTS = (1.5, 0.5)
    R_PLACEBO_SEED = 201
    #: audit trail: one JSON line per stake decision (pair, current_time, last analyzed row date, value, weight)
    ATR_LOG: str | None = None
    MODEL_KEY_IGNORED = ("ATR_CUTS", "ATR_WEIGHTS", "ATR_SOURCE", "ATR_PLACEBO_SEED", "ATR_PLACEBO_SHARE", "ATR_LOG", "BW_CUTS",
                         "VOLREG_CUT", "CASCADE_SOURCE", "CASCADE_K",
                         "CASCADE_W", "CASCADE_PLACEBO_SHARE", "CASCADE_PLACEBO_SEED", "R_SOURCE", "R_TABLE", "R_WEIGHTS", "R_PLACEBO_SEED")
    MODEL_KEY_METHODS_IGNORED = ("custom_stake_amount", "atr_weight", "r_weight")

    _warned = False
    _r_hi = None
    _volreg = None

    def volreg_at(self, bar) -> float:
        if self._volreg is None:
            type(self)._volreg = volreg_series(self.config["datadir"], self.config["exchange"]["pair_whitelist"])
        s = self._volreg
        i = s.index.searchsorted(bar, side="right") - 1
        return float(s.iloc[i]) if i >= 0 else float("nan")

    def losers_today(self, current_time) -> int:
        """distinct pairs with a trade closed at a loss in [UTC day start, current_time)."""
        from freqtrade.persistence import Trade

        t0 = pd.Timestamp(current_time).tz_convert("UTC").floor("D")
        now = pd.Timestamp(current_time).tz_convert("UTC")
        seen = set()
        for tr in Trade.get_trades_proxy(is_open=False):
            cd = tr.close_date_utc if getattr(tr, "close_date_utc", None) is not None else tr.close_date
            if cd is None:
                continue
            cd = pd.Timestamp(cd)
            cd = cd.tz_localize("UTC") if cd.tzinfo is None else cd.tz_convert("UTC")
            if t0 <= cd < now and float(tr.close_profit_abs or 0.0) < 0:
                seen.add(tr.pair)
        return len(seen)

    def cascade_weight(self, pair: str, bar, current_time) -> tuple[float, object]:
        if self.CASCADE_SOURCE is None:
            return 1.0, None
        if self.CASCADE_SOURCE == "count":
            k = self.losers_today(current_time)
            return (float(self.CASCADE_W) if k >= self.CASCADE_K else 1.0), k
        if self.CASCADE_SOURCE == "placebo":
            ts = int((bar - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1))
            u = float(placebo_u(pair, np.array([ts]), self.CASCADE_PLACEBO_SEED)[0])
            return (float(self.CASCADE_W) if u < self.CASCADE_PLACEBO_SHARE else 1.0), u
        raise ValueError(f"CASCADE_SOURCE {self.CASCADE_SOURCE!r}")

    def r_weight(self, pair: str, bar) -> tuple[float, object]:
        """(weight, hi flag or None) for the second tilt at signal bar `bar`."""
        if self.R_SOURCE is None:
            return 1.0, None
        if self.R_SOURCE == "placebo":
            ts = int((bar - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1))
            hi = bool(placebo_u(pair, np.array([ts]), self.R_PLACEBO_SEED)[0] < 0.5)
        elif self.R_SOURCE == "table":
            if self._r_hi is None:
                t = pd.read_feather(self.R_TABLE)
                t = t[t["train_timerange"] == getattr(self, "MODEL_TRAIN_TIMERANGE", None)]
                self._r_hi = dict(zip(zip(t["pair"], pd.to_datetime(t["date"], utc=True)), t["hi"].astype(bool)))
            hi = self._r_hi.get((pair, bar))
            if hi is None:
                return 1.0, None
        else:
            raise ValueError(f"R_SOURCE {self.R_SOURCE!r}")
        return float(self.R_WEIGHTS[0] if hi else self.R_WEIGHTS[1]), hi

    def atr_weight(self, pair: str, current_time=None) -> float:
        key = getattr(self, "MODEL_TRAIN_TIMERANGE", None)
        cut = self.ATR_CUTS.get(key)
        if cut is None:
            if key not in self.ATR_CUTS and not self._warned:
                self._warned = True
                log.warning("%s has no cut for the training dates %s: it does not size or filter, every stake is the plain stake",
                            type(self).__name__, key)
            return 1.0
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or len(df) < 40:
            return 1.0
        v = bb_width_last(df) if self.ATR_SOURCE in ("bbw", "bbw_volreg", "bbw_placebo") else atr_pct_roll_last(df)
        if self.ATR_SOURCE == "placebo":
            ts = int((df["date"].iloc[-1] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1))
            hi = bool(placebo_u(pair, np.array([ts]), self.ATR_PLACEBO_SEED)[0] < self.ATR_PLACEBO_SHARE)
        elif self.ATR_SOURCE in ("atr", "bbw"):
            if not np.isfinite(v):
                return 1.0
            hi = v > float(cut)
        elif self.ATR_SOURCE == "both":
            bw = bb_width_last(df)
            if not (np.isfinite(v) and np.isfinite(bw)):
                return 1.0
            hi = v > float(cut) and bw > float(self.BW_CUTS[self.MODEL_TRAIN_TIMERANGE])
        elif self.ATR_SOURCE in ("bbw_volreg", "bbw_placebo"):
            if not np.isfinite(v):
                return 1.0
            if self.ATR_SOURCE == "bbw_volreg":
                vr = self.volreg_at(df["date"].iloc[-1])
                second = not (vr < self.VOLREG_CUT)          # NaN = on (026 behaviour)
            else:
                ts = int((df["date"].iloc[-1] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1))
                vr = float(placebo_u(pair, np.array([ts]), self.ATR_PLACEBO_SEED)[0])
                second = vr >= self.ATR_PLACEBO_SHARE
            hi = v > float(cut) and second
        else:
            raise ValueError(f"ATR_SOURCE {self.ATR_SOURCE!r}")
        w = float(self.ATR_WEIGHTS[0] if hi else self.ATR_WEIGHTS[1])
        rw, rhi = (1.0, None) if w == 0 else self.r_weight(pair, df["date"].iloc[-1])
        w_atr, w = w, w * rw
        cw, ck = (1.0, None) if w == 0 else self.cascade_weight(pair, df["date"].iloc[-1], current_time)
        w = w * cw
        if self.ATR_LOG:
            with open(self.ATR_LOG, "a") as fh:
                fh.write(json.dumps({"pair": pair, "current_time": str(current_time), "last_row": str(df["date"].iloc[-1]),
                                     "atr_pct_roll": v, "cut": float(cut), "w": w, "w_atr": w_atr,
                                     "r_hi": rhi,
                                     "bb_width": bb_width_last(df) if self.ATR_SOURCE == "both" else None,
                                     "second": vr if self.ATR_SOURCE in ("bbw_volreg", "bbw_placebo") else None,
                                     "cascade": ck, "cw": cw}) + "\n")
        return w

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        stake = super().custom_stake_amount(
            pair, current_time, current_rate, proposed_stake * self.atr_weight(pair, current_time),
            min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        return min(stake, max_stake)
