# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""Vol-expansion heads (research/vx_heads/preregistration.json, stage 1): NNMT_LR_RI_AH with its five auxiliary
heads re-targeted to a move / no-move ladder. Slot -> label: regime vx8, risk vx16, momentum vx48, flow vx96,
profit vx192 (NNMT/_vx_labels.py; k_H from research/vx_heads/stage0.json, f00's training window).

Encoding in the existing 3-class heads: no move = class 1 (the middle class), move = class 2, class 0 never
labelled -- so 'move' = 1 - p(middle). The trading label is untouched: every task target is computed as
before (get_trading_classes reads them), then only the five auxiliary labels are replaced."""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))

import _vx_labels as V
from NNMT_LR_RI_AH import NNMT_LR_RI_AH


class NNMT_LR_RI_VX(NNMT_LR_RI_AH):
    #: horizon (bars) and k (x ATR) per auxiliary slot; k from research/vx_heads/stage0.json
    VX_SLOTS = {"regime": (8, 2.9697), "risk": (16, 4.405), "momentum": (48, 8.096),
                "flow": (96, 11.7736), "profit": (192, 17.136)}
    MODEL_KEY_ATTRIBUTES = ("VX_SLOTS",)
    MODEL_KEY_METHODS = ("get_training_labels", "get_class_weights")

    def get_training_labels(self, dataframe):
        labels = super().get_training_labels(dataframe)
        n = len(labels["trading"])
        off = len(dataframe) - n
        hi, lo, cl = (dataframe[c].to_numpy(float)[off:] for c in ("high", "low", "close"))
        for task, (h, k) in self.VX_SLOTS.items():
            vx = V.vx_label(hi, lo, cl, h, k)
            # no future bars (end of the loaded window) -> no move, as the other targets fill their neutral class
            y = np.where(vx == 1.0, 2, 1).astype(int)
            labels[task] = y
            self.class_weights[task] = self.get_class_weights(y)
            self.dbg_curr_df.loc[off:, f"%train_{task}"] = y
        return labels

    def get_class_weights(self, category_array):
        """NNMTStrategy's balanced weights over the classes PRESENT, indexed by class id over all 3 classes
        (the parent indexes an array sized by the number of classes present: a {1, 2} label overflows it).
        Identical to the parent when all three classes are present."""
        counts = np.bincount(np.asarray(category_array, dtype=int), minlength=3).astype(float)
        present = counts > 0
        w = np.zeros(3)
        w[present] = counts.sum() / (present.sum() * counts[present])
        return w / w.sum()
