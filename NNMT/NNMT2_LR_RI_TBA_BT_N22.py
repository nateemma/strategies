"""research/bear2022 A/B (ab_preregistration.json): mt2b (NNMT2_LR_RI_TBA_BT) trained WITHOUT 2022. Training rows from
2021-12-30 (the longest label, vx192, looks 192 bars = 2 days ahead) to 2023-01-01 are dropped before the train /
validation split (_train_exclude.py). Everything else, including the transition stand-in, is mt2b's."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from _train_exclude import TrainExcludeMixin
from NNMT2_LR_RI_TBA_BT import NNMT2_LR_RI_TBA_BT


class NNMT2_LR_RI_TBA_BT_N22(TrainExcludeMixin, NNMT2_LR_RI_TBA_BT):
    TRAIN_EXCLUDE = ("2021-12-30", "2023-01-01")
