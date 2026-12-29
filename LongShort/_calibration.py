# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Numbers the long side learns from its training data (specs/122-long-short-class FR-019), saved as calibration.json beside the model:

  cut         band-width cut: the WIDTH_SHARE quantile of band width over the bars the entry rule allows
  threshold   the model's median buy probability over the entries that pass the cut (above it the stake is larger)
  volatility  the volatility of those entries, sorted: what "more volatile than usual" is measured against

An entry is the first bar of a run of signals, as only that one can open a trade. The numbers are learned only in the run that trains
the model. A model without the file is refused: numbers learned from other candles would not belong to it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _long_book import VOL_BARS


def learn(frames: list, guard: float, width: float, share: float) -> dict:
    """`frames`: per coin a table with date, close, guard_metric, bb_width and p_buy over the training span"""
    ok = [(f["guard_metric"] < guard) & (f["bb_width"] > width) & (f["volume"] > 0) for f in frames]
    cut = float(np.quantile(np.concatenate([f["bb_width"][m] for f, m in zip(frames, ok)]), share))
    shares = {q: float(np.quantile(np.concatenate([f["bb_width"][m] for f, m in zip(frames, ok)]), q)) for q in (.5, .6, .7, .8, .9)}
    p, v = [], []
    for f, m in zip(frames, ok):
        on = m & (f["bb_width"] >= cut)
        first = (on & ~on.shift(1, fill_value=False)).to_numpy()
        vol = np.log(f["close"]).diff().rolling(VOL_BARS).std().to_numpy()
        q = f["p_buy"].to_numpy(float)
        keep = first & np.isfinite(vol) & np.isfinite(q)
        p.append(q[keep])
        v.append(vol[keep])
    p, v = np.concatenate(p), np.sort(np.concatenate(v))
    if len(p) < 50:
        raise ValueError(f"only {len(p)} training entries: too few to learn the long side's numbers from")
    return {"cut": cut, "threshold": round(float(np.median(p)), 4), "volatility": [float(x) for x in v], "entries": len(p), "shares": shares}


class CalibrationMixin:
    LEARNED = None                        # the numbers themselves, instead of the model's file (our own tests)
    WIDTH_SHARE = 0.9
    MODEL_KEY_IGNORED = ("LEARNED", "WIDTH_SHARE")
    MODEL_KEY_METHODS_IGNORED = ("learned", "calibration_file", "_train_keyed", "_learn_now", "get_entry_conditions")

    def calibration_file(self) -> Path:
        return Path(self.get_model_path()).parent / "calibration.json"

    def _train_keyed(self, *args, **kwargs):
        super()._train_keyed(*args, **kwargs)
        self._learn_due = True

    def _learn_now(self) -> None:
        """right after training: the frames of every long coin, with this model's probabilities"""
        self._learn_due = False
        frames = []
        for d in self.df_array:
            d = d.copy()
            super().get_entry_conditions(d)
            frames.append(pd.DataFrame({c: d[c].to_numpy() for c in ("date", "close", "volume", "guard_metric", "bb_width")}
                                       | {"p_buy": d["%predict_prob_buy"].to_numpy(float)}))
        x = learn(frames, self.GBB_GUARD, self.GBB_BB_WIDTH, self.WIDTH_SHARE)
        x["trained_on"] = [str(min(f["date"].iloc[0] for f in frames)), str(max(f["date"].iloc[-1] for f in frames))]
        self.calibration_file().write_text(json.dumps(x) + "\n")

    def learned(self) -> dict:
        if self.LEARNED is not None:
            return self.LEARNED
        x = self.__dict__.get("_learned")
        if x is None:
            f = self.calibration_file()
            if not f.is_file():
                raise ValueError(f"{f} is missing: train the model with this strategy (LongShort/README.md), which writes it")
            x = self._learned = json.loads(f.read_text())
        return x

    def get_entry_conditions(self, dataframe):
        window = getattr(self, "MODEL_TRAIN_TIMERANGE", None)
        if self.__dict__.get("_learn_due"):
            self.WIDTH_CUTS = {window: 0.0}            # for the probabilities only: the cut is not known yet
            self._learn_now()
        x = self.learned()
        self.WIDTH_CUTS = {window: x["cut"]}
        self.prediction_threshold.value = x["threshold"]
        return super().get_entry_conditions(dataframe)
