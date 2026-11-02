# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up (user request 2026-11-02): NNMT2_LR_RI_TBA_BT with a DIRECTION-ONLY signal head.

- signal: 2-class down / up on the same ATR triple barrier (+-4 x ATR(14)/close within 48 bars): up = upper
  barrier first, down = lower barrier first. Timeouts and same-bar ties carry NO signal loss: their label is
  UNKNOWN (-1) and one-hot encodes to an all-zero row (NNMT/_regime_state.py's convention: zero focal loss,
  skipped by the validation metrics, so val_signal_mcc is measured on barrier-hit rows only). The loss mean is
  still over the whole batch, so the masked share (~21% of rows) scales the signal task's weight down a little.
- every other head, input and setting is NNMT2_LR_RI_TBA_BT's (the binary trading head still feeds the signal
  head behind the stop-gradient).
- sizer readout: p(up) (research/head_sizer/nnmt2d).
"""

import sys
from pathlib import Path

import numpy as np
from pandas import DataFrame

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from Framework.TrainingSignals import labels_triple_barrier, labels_triple_barrier_sell
from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT
from _regime_state import UNKNOWN, _MaskedOneHot


class NNMT2_LR_RI_TBA_BT_DIR(NNMT2_LR_RI_TBA_BT):
    HEAD_SPECS = {**NNMT2_LR_RI_TBA_BT.HEAD_SPECS,
                  "signal": {**NNMT2_LR_RI_TBA_BT.HEAD_SPECS["signal"], "classes": 2, "target": 1}}
    HEAD_CLASSES = {**NNMT2_LR_RI_TBA_BT.HEAD_CLASSES, "signal": ("down", "up")}
    MODEL_KEY_METHODS = ("signal_labels", "get_training_labels", "get_class_weights", "get_training_class_weights")

    def signal_labels(self, dataframe: DataFrame) -> np.ndarray:
        tb = self.SIGNAL_TBATR
        kw = {"horizon": tb["horizon"], "pt": 1e-9, "sl": 1e-9, "atr_scale": tb["atr_scale"]}
        up = labels_triple_barrier(dataframe, min_gain=None, **kw).to_numpy() > 0.5
        dn = labels_triple_barrier_sell(dataframe, min_loss=None, **kw).to_numpy() > 0.5
        y = np.full(len(dataframe), UNKNOWN, dtype=int)
        y[up] = 1
        y[dn & ~up] = 0
        return y

    def get_training_labels(self, dataframe: DataFrame):
        if self.dataframeUtils is not None and not isinstance(self.dataframeUtils, _MaskedOneHot):
            self.dataframeUtils.__class__ = _MaskedOneHot  # same state; UNKNOWN -> all-zero one-hot row
        return super().get_training_labels(dataframe)

    def get_class_weights(self, category_array, n_classes: int = 3):
        y = np.asarray(category_array, dtype=int)
        return super().get_class_weights(y[y != UNKNOWN], n_classes)

    def get_training_class_weights(self, train_labels=None, validation_labels=None):
        """As the parent's, over labelled rows only (an all-zero row would argmax to class 0)."""
        if isinstance(train_labels, dict):
            train_labels = {t: np.asarray(v)[np.asarray(v).sum(axis=1) > 0] for t, v in train_labels.items()}
        return super().get_training_class_weights(train_labels, validation_labels)
