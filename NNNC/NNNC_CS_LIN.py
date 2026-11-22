"""069 model-type check (research/model_type/lin/preregistration.json): `NNNC_CS_ARO` with ARO's
LSTM_RAW replaced by the RIDGE linear classifier (flatten the window -> one Linear -> softmax).
Inputs, window, label, training loop, entries and the sizer are cs_aro's; new model key -> own weights."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO import NNNC_CS_ARO
from NNNClassifierMLX import ClassifierTypeMLX


class NNNC_CS_LIN(NNNC_CS_ARO):
    classifier_type = ClassifierTypeMLX.RIDGE
