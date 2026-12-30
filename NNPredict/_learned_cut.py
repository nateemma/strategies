# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""AtrSizerMixin's band-width cut learned in training (specs/125-learned-width-numbers): the median band width over the bars of the training
span on which the model and the entry rule give a buy signal. Saved as calibration.json beside the model; a model without it is refused.
Goes in front of AtrSizerMixin, with ATR_SOURCE = "bbw"."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "LongShort"))
from _calibration import CalibrationMixin  # noqa: E402


class LearnedCutMixin(CalibrationMixin):
    MODEL_KEY_METHODS_IGNORED = ("_learn_now", "get_entry_conditions")

    def _learn_now(self) -> None:
        self._learn_due = False
        w = []
        for d in self.df_array:
            d = d.copy()
            on = np.asarray(super(CalibrationMixin, self).get_entry_conditions(d), bool) & (d["volume"].to_numpy() > 0)
            c = d["close"].astype(float).rolling(20)
            w.append((4 * c.std() / c.mean()).to_numpy()[on])          # as _atr_sizer.bb_width_last
        w = np.concatenate(w)
        w = w[np.isfinite(w)]
        if len(w) < 50:
            raise ValueError(f"only {len(w)} training signals: too few to learn the band-width cut from")
        x = {"cut": float(np.median(w)), "signals": len(w),
             "trained_on": [str(min(d["date"].iloc[0] for d in self.df_array)), str(max(d["date"].iloc[-1] for d in self.df_array))]}
        self.calibration_file().write_text(json.dumps(x) + "\n")

    def get_entry_conditions(self, dataframe):
        if self.__dict__.get("_learn_due"):
            self._learn_now()
        self.ATR_CUTS = {getattr(self, "MODEL_TRAIN_TIMERANGE", None): self.learned()["cut"]}
        return super(CalibrationMixin, self).get_entry_conditions(dataframe)
