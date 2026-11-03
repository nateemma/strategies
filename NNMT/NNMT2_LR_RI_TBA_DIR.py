# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up (user request 2026-11-02): NNMT2_LR_RI_TBA with a DIRECTION-ONLY signal head, and no trading input.

- signal: 2-class down / up on the ATR triple barrier, as NNMT2_LR_RI_TBA_BT_DIR (MT2D): up = upper barrier first,
  down = lower barrier first; timeouts and same-bar ties are UNKNOWN (-1) -> all-zero one-hot (no loss, skipped by
  the validation metrics). The loss mean is still over the whole batch (masked share ~21% on f00).
- every other head, input and setting is NNMT2_LR_RI_TBA's (MT2A): 3-class gbb_path trading head, signal inputs =
  the five vx heads only. MT2D = this + the binary trading head as a signal input.
- sizer readout: p(up) (research/head_sizer/nnmt2e).
"""

import sys
from pathlib import Path

import numpy as np
from pandas import DataFrame

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from Framework.TrainingSignals import labels_triple_barrier, labels_triple_barrier_sell
from NNMT2_LR_RI_TBA import NNMT2_LR_RI_TBA
from _regime_state import UNKNOWN, _MaskedOneHot


class NNMT2_LR_RI_TBA_DIR(NNMT2_LR_RI_TBA):
    HEAD_SPECS = {**NNMT2_LR_RI_TBA.HEAD_SPECS,
                  "signal": {**NNMT2_LR_RI_TBA.HEAD_SPECS["signal"], "classes": 2, "target": 1}}
    HEAD_CLASSES = {**NNMT2_LR_RI_TBA.HEAD_CLASSES, "signal": ("down", "up")}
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
