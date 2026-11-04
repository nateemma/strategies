"""Label oracle on mt2b (lookahead CEILING; research/bear2022): NNMT2_LR_RI_TBA_BT's setup with entries where NNMT's
gbb_path trading label is a genuine BUY (utils/LabelOracle.py). mt2b's trading head is binary (trade / no trade), so
the 3-class label comes from NNMTStrategy.get_training_labels."""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT
from NNMTStrategy import NNMTStrategy
from utils.LabelOracle import LabelOracleMixin


class NNMT2_LR_RI_TBA_BT_ORA(LabelOracleMixin, NNMT2_LR_RI_TBA_BT):
    def _oracle_targets(self, dataframe) -> np.ndarray:
        return np.asarray(NNMTStrategy.get_training_labels(self, dataframe)["trading"])
