"""057e entry/exit arms (research/entry_q90/preregistration.json). Post-model only: the model key is unchanged.

Entry (replaces the model's rolling-z buy flag inside ENTRY_MODE trigger_and_model):
  Q90_SOURCE None       the strategy's own entry, untouched (null arm)
             "cut"      gbb trigger AND %predict_gain >= Q90_CUTS[MODEL_TRAIN_TIMERANGE]
             "placebo"  gbb trigger AND seeded hash of (pair, signal bar) < Q90_PLACEBO_SHARE
Exit:
  HOLD_BARS None        the strategy's exits, untouched
            h           exit at the close of the h-th bar after entry (entry at bar t+1 open, exit at t+h close, the
                        model's own forward-return window); ROI, exit signals and the framework's custom exits are off;
                        the stop is off too unless HOLD_KEEP_STOP (057f) keeps the strategy's own stop
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "NNNC"))
from _burst_sizer import placebo_u  # noqa: E402


class Q90EntryMixin:
    Q90_SOURCE: str | None = None
    Q90_CUTS: dict = {}
    Q90_PLACEBO_SHARE = 0.25
    Q90_PLACEBO_SEED = 801
    HOLD_BARS: int | None = None
    HOLD_KEEP_STOP = False          # 057f: True keeps the strategy's own (custom, trailing) stop alongside the hold exit
    Q90_CONFIRM = 1                 # 057g: 2 = enter only on the 2nd consecutive bar the rule holds (placebo: the 2nd
    #                                 consecutive gbb bar, then the hash)
    MODEL_KEY_IGNORED = ("Q90_SOURCE", "Q90_CUTS", "Q90_PLACEBO_SHARE", "Q90_PLACEBO_SEED", "HOLD_BARS", "HOLD_KEEP_STOP",
                         "Q90_CONFIRM")

    _q90_pair = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.HOLD_BARS:
            cls.minimal_roi = {"0": 100.0}
            if not cls.HOLD_KEEP_STOP:
                cls.stoploss = -0.99
                cls.use_custom_stoploss = False
            # use_exit_signal stays True: freqtrade evaluates custom_exit only when it is (interface.should_exit);
            # the strategy's exit SIGNALS are suppressed in populate_exit_trend instead (amendment 1)

    def populate_entry_trend(self, dataframe, metadata: dict):
        self._q90_pair = metadata.get("pair")
        return super().populate_entry_trend(dataframe, metadata)

    def populate_exit_trend(self, dataframe, metadata: dict):
        if self.HOLD_BARS:
            dataframe.loc[:, "exit_tag"] = ""
            dataframe["exit_long"] = 0
            return dataframe
        return super().populate_exit_trend(dataframe, metadata)

    def get_entry_conditions(self, dataframe):
        mask = super().get_entry_conditions(dataframe)          # computes predictions (%predict_gain) and tags
        if self.Q90_SOURCE is None:
            return mask
        got = self._evaluate_triggers(dataframe)
        if isinstance(got, str):
            return self._refuse(got, len(dataframe))
        _, masks, _ = got
        trig = np.logical_or.reduce(masks)
        if int(self.Q90_CONFIRM) not in (1, 2):
            raise ValueError(f"Q90_CONFIRM {self.Q90_CONFIRM!r}")
        confirm = int(self.Q90_CONFIRM) == 2
        if self.Q90_SOURCE == "cut":
            cut = self.Q90_CUTS.get(getattr(self, "MODEL_TRAIN_TIMERANGE", None))
            if cut is None:
                return self._refuse(f"no Q90 cut for {getattr(self, 'MODEL_TRAIN_TIMERANGE', None)}", len(dataframe))
            keep = dataframe["%predict_gain"].to_numpy(float) >= float(cut)
        elif self.Q90_SOURCE == "placebo":
            ts = ((pd.to_datetime(dataframe["date"], utc=True) - pd.Timestamp(0, tz="UTC"))
                  // pd.Timedelta(seconds=1)).to_numpy()
            keep = placebo_u(self._q90_pair, ts, self.Q90_PLACEBO_SEED) < self.Q90_PLACEBO_SHARE
        else:
            raise ValueError(f"Q90_SOURCE {self.Q90_SOURCE!r}")
        if confirm and self.Q90_SOURCE == "cut":
            rule = trig & keep
            new = rule & np.r_[False, rule[:-1]]                 # the rule held on this bar AND the bar before
        elif confirm:
            new = trig & np.r_[False, trig[:-1]] & keep          # 2nd consecutive gbb bar, then the hash
        else:
            new = trig & keep
        self._st_tags = self._model_tags(new, len(dataframe))
        return new

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if self.HOLD_BARS:
            age = pd.Timestamp(current_time) - pd.Timestamp(trade.open_date_utc)
            # backtesting fills a custom exit at the OPEN of the evaluated candle: exiting at the open of bar t+h+1 (age h
            # bars) = the close of bar t+h, the model's own forward window (amendment 1)
            if age >= pd.Timedelta(minutes=15 * int(self.HOLD_BARS)):
                return f"hold{int(self.HOLD_BARS)}"
            return None
        return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
