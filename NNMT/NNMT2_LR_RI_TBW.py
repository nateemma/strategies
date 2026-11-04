# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up (user request 2026-11-04, research/nnmt2/mt2w/preregistration.json): MT2T with the DIRECTION loss
weighted by barrier size (MT2W). A direction call on a 4% barrier is worth ~4x one on a 1% barrier in P&L, but MT2T's
signal head weighs every hit row the same; here each signal row's focal loss is multiplied by

    s = 2 ** (b / 8),  b = clip(round(8 x log2(w / 0.02)), -16, 15),   w = SIGNAL_TBATR atr_scale x ATR14 / close

(the row's barrier, quantised to 32 log buckets, 0.25x..3.67x a 2% barrier), then divided by the mean s over the
labelled (hit) training rows, so the signal task's total loss weight is unchanged. Timeouts stay masked (zero loss).
Every other head, label, input, the checkpoint rule (val_signal_mcc, unweighted) and the entry rule are
NNMT2_LR_RI_TBE's.

Plumbing: the bucket rides through prepare_training_data as a pseudo-task (SIGW_KEY, one-hot over 32 classes, sliced
with the labels), is decoded to an (N,) weight under ROW_WEIGHT_KEY, and the classifier's opt-in row_weights hook
(Predictors/MLXClassifierMultiTask.py) applies it to the signal loss only.
"""

import sys
from pathlib import Path

import numpy as np
from pandas import DataFrame

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from Framework import TrainingSignals
from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE

SIGW_KEY = "_sigw_bucket"
ROW_WEIGHT_KEY = "_signal_row_weight"


class NNMT2_LR_RI_TBW(NNMT2_LR_RI_TBE):
    SIGNAL_ROW_WEIGHT = {"ref": 0.02, "per_octave": 8, "lo": -16, "hi": 15}
    MODEL_KEY_ATTRIBUTES = ("SIGNAL_ROW_WEIGHT",)
    MODEL_KEY_METHODS = ("barrier_bucket", "get_training_labels", "_task_num_classes", "prepare_training_data",
                         "get_training_class_weights", "_apply_classifier_overrides")

    def barrier_bucket(self, dataframe: DataFrame) -> np.ndarray:
        """0..31 bucket of w = atr_scale x ATR14 / close per row (bucket - 16 = octaves x per_octave from ref)."""
        r = self.SIGNAL_ROW_WEIGHT
        c = np.maximum(dataframe["close"].to_numpy(float), 1e-12)
        w = np.maximum(self.SIGNAL_TBATR["atr_scale"] * TrainingSignals._atr(dataframe) / c, 1e-12)
        b = np.clip(np.round(r["per_octave"] * np.log2(w / r["ref"])), r["lo"], r["hi"])
        return np.nan_to_num(b, nan=0.0).astype(int) - r["lo"]

    def get_training_labels(self, dataframe: DataFrame):
        labels = super().get_training_labels(dataframe)
        off = len(dataframe) - len(labels["trading"])
        labels[SIGW_KEY] = self.barrier_bucket(dataframe)[off:]  # ATR over the whole frame, rows as the labels
        return labels

    def _task_num_classes(self, task: str) -> int:
        r = self.SIGNAL_ROW_WEIGHT
        return r["hi"] - r["lo"] + 1 if task == SIGW_KEY else super()._task_num_classes(task)

    def prepare_training_data(self, dataframes, labels_list, norm: bool = True, pair_names=None):
        tr, te, ytr, yte, w = super().prepare_training_data(dataframes, labels_list, norm=norm, pair_names=pair_names)
        r = self.SIGNAL_ROW_WEIGHT
        s = {k: 2.0 ** ((np.asarray(y.pop(SIGW_KEY)).argmax(axis=1) + r["lo"]) / r["per_octave"])
             for k, y in (("train", ytr), ("test", yte))}
        hit = np.asarray(ytr["signal"]).sum(axis=1) > 0
        mean = float(s["train"][hit].mean())
        ytr[ROW_WEIGHT_KEY], yte[ROW_WEIGHT_KEY] = (s["train"] / mean).astype(np.float32), (s["test"] / mean).astype(np.float32)
        print(f"    signal row weights: mean over hit rows {mean:.3f} -> 1; train quantiles "
              f"{np.round(np.quantile(ytr[ROW_WEIGHT_KEY][hit], [0.1, 0.5, 0.9]), 3).tolist()}")
        return tr, te, ytr, yte, w

    def get_training_class_weights(self, train_labels=None, validation_labels=None):
        strip = lambda d: {k: v for k, v in d.items() if k != ROW_WEIGHT_KEY} if isinstance(d, dict) else d
        return super().get_training_class_weights(strip(train_labels), strip(validation_labels))

    def _apply_classifier_overrides(self, clf) -> None:
        super()._apply_classifier_overrides(clf)
        if clf is not None:
            clf.row_weights = {"signal": ROW_WEIGHT_KEY}
