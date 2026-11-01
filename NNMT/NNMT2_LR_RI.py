# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 NNMT2 on NNMT_LR_RI's inputs (24 indicators + raw8), operating point, scalers, guards and exits: the seven
NNMT2 heads (NNMT2Strategy.HEAD_SPECS), one LSTM each (ClassifierTypeMLX.LSTM_HEADS)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

try:
    from NNMT.NNMTClassifierMLX import ClassifierTypeMLX
except ModuleNotFoundError as e:  # no MLX on this host: stay importable
    if not (e.name or "").startswith("mlx"):
        raise
    from utils.MLXAbsent import ClassifierTypeMLX
from NNMT2Strategy import NNMT2Strategy
from NNMT_LR_RI import NNMT_LR_RI


class NNMT2_LR_RI(NNMT2Strategy, NNMT_LR_RI):
    classifier_type = ClassifierTypeMLX.LSTM_HEADS
