# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057 group C (research/model_check/build_bc.py; GENERATED): cs_tba's model (ATR-scaled triple barrier,
rows with volume > 0, ARO's 24 inputs and seq_len) with the Transformer encoder. Model only: ARO's entries, no sizer."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _atr_barrier_label import AtrBarrierLabelMixin
from NNNC_A_Raw_Open import NNNC_A_Raw_Open
from NNNClassifierMLX import ClassifierTypeMLX


class NNNC_AT_TRANSFORMER(AtrBarrierLabelMixin, NNNC_A_Raw_Open):
    TRAIN_ROW_FILTER = (("volume", "gt", 0.0),)
    MODEL_KEY_ATTRIBUTES = ("TRAIN_ROW_FILTER",)
    classifier_type = ClassifierTypeMLX.Transformer
