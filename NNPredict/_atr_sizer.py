"""Capital-neutral ATR% stake tilt (feature 056i, research/atr_sizer/preregistration.json).

stake = proposed x ATR_WEIGHTS[0] when the signal bar's atr_pct_roll (20-bar mean of ATR(14)/close) is above
ATR_CUTS[MODEL_TRAIN_TIMERANGE], else x ATR_WEIGHTS[1]. The cut is the median over the fold's training
candidates, so the 1.5 / 0.5 default is capital-neutral at the training share. A fold with no cut stakes x 1.
ATR_SOURCE "placebo" replaces the flag with a seeded hash of (pair, bar) below ATR_PLACEBO_SHARE. Post-model only:
nothing here shapes the weights, so the model key is unchanged.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import talib.abstract as ta

sys.path.append(str(Path(__file__).resolve().parents[1] / "NNNC"))
from _burst_sizer import placebo_u  # noqa: E402

TAIL = 1200


def atr_pct_roll_last(df: pd.DataFrame) -> float:
    d = df.iloc[-TAIL:]
    atr = ta.ATR(d, timeperiod=14) / d["close"].astype(float)
    return float(atr.rolling(20).mean().iloc[-1])


class AtrSizerMixin:
    #: MODEL_TRAIN_TIMERANGE -> atr_pct_roll cut (None = no tilt for that fold)
    ATR_CUTS: dict = {}
    ATR_WEIGHTS = (1.5, 0.5)
    ATR_SOURCE = "atr"               # "atr" | "placebo"
    ATR_PLACEBO_SEED = 56
    ATR_PLACEBO_SHARE = 0.5
    #: audit trail: one JSON line per stake decision (pair, current_time, last analyzed row date, value, weight)
    ATR_LOG: str | None = None
    MODEL_KEY_IGNORED = ("ATR_CUTS", "ATR_WEIGHTS", "ATR_SOURCE", "ATR_PLACEBO_SEED", "ATR_PLACEBO_SHARE", "ATR_LOG")
    MODEL_KEY_METHODS_IGNORED = ("custom_stake_amount", "atr_weight")

    def atr_weight(self, pair: str, current_time=None) -> float:
        cut = self.ATR_CUTS.get(getattr(self, "MODEL_TRAIN_TIMERANGE", None))
        if cut is None:
            return 1.0
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or len(df) < 40:
            return 1.0
        v = atr_pct_roll_last(df)
        if self.ATR_SOURCE == "placebo":
            ts = int((df["date"].iloc[-1] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1))
            hi = bool(placebo_u(pair, np.array([ts]), self.ATR_PLACEBO_SEED)[0] < self.ATR_PLACEBO_SHARE)
        elif self.ATR_SOURCE == "atr":
            if not np.isfinite(v):
                return 1.0
            hi = v > float(cut)
        else:
            raise ValueError(f"ATR_SOURCE {self.ATR_SOURCE!r}")
        w = float(self.ATR_WEIGHTS[0] if hi else self.ATR_WEIGHTS[1])
        if self.ATR_LOG:
            with open(self.ATR_LOG, "a") as fh:
                fh.write(json.dumps({"pair": pair, "current_time": str(current_time), "last_row": str(df["date"].iloc[-1]),
                                     "atr_pct_roll": v, "cut": float(cut), "w": w}) + "\n")
        return w

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        stake = super().custom_stake_amount(
            pair, current_time, current_rate, proposed_stake * self.atr_weight(pair, current_time),
            min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        return min(stake, max_stake)
