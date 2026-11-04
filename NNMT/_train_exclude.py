"""Drop a date range from an NNMT model's TRAINING rows (research/bear2022/ab_preregistration.json: mt2b trained with vs
without 2022). Rows whose date is in [start, end) are removed from each pair's frame and labels BEFORE
prepare_training_data's train / validation split, so the model trains as if the range never existed: the validation
tail is the last share of the remaining rows, and the per-pair frame stays one sequence (the seq_len - 1 windows that
straddle the gap read bars from both sides of it, none from inside). Indicators were computed on the full frame
before this point, so rows after the gap still carry trailing inputs from inside it (as live warm-up would).

Declare TRAIN_EXCLUDE = ("YYYY-MM-DD[ HH:MM]", "YYYY-MM-DD[ HH:MM]") (UTC); None = unchanged. Start it the longest
label horizon early so no kept row's label reads into the range."""

import numpy as np
import pandas as pd


class TrainExcludeMixin:
    TRAIN_EXCLUDE = None
    MODEL_KEY_ATTRIBUTES = ("TRAIN_EXCLUDE",)
    MODEL_KEY_METHODS = ("_train_keep", "prepare_training_data")

    def _train_keep(self, dataframe) -> np.ndarray:
        a, b = (pd.Timestamp(x, tz="UTC") for x in self.TRAIN_EXCLUDE)
        d = pd.to_datetime(dataframe["date"], utc=True)
        return ~((d >= a) & (d < b)).to_numpy()

    def prepare_training_data(self, dataframes, labels_list, norm: bool = True, pair_names=None):
        if self.TRAIN_EXCLUDE is None:
            return super().prepare_training_data(dataframes, labels_list, norm=norm, pair_names=pair_names)
        frames, labs, report = [], [], []
        for i, (df, lab) in enumerate(zip(dataframes, labels_list)):
            n = min([len(df)] + [len(v) for v in lab.values()])  # super aligns frame and labels from the start
            df = df.iloc[:n]
            keep = self._train_keep(df)
            frames.append(df[keep].reset_index(drop=True))
            labs.append({k: np.asarray(v)[:n][keep] for k, v in lab.items()})
            report.append((pair_names[i] if pair_names else i, n, int((~keep).sum())))
        dropped = sum(r[2] for r in report)
        print(f"    train exclude {self.TRAIN_EXCLUDE}: dropped {dropped} of {sum(r[1] for r in report)} rows "
              f"({', '.join(f'{p} {d}' for p, _, d in report)})", flush=True)
        self._train_exclude_report = {"range": list(self.TRAIN_EXCLUDE), "dropped": dropped,
                                      "pairs": [list(map(str, r)) for r in report]}
        return super().prepare_training_data(frames, labs, norm=norm, pair_names=pair_names)
