# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057 follow-up option 3 (user choice 2026-11-18, research/nnmt2/rs/preregistration.json): mt2d
(NNMT2_LR_RI_TBA_BT_DIR) whose direction-only signal head is trained on the SIGN OF THE 48-BAR RETURN a trade
entered on the next bar would earn, instead of which ATR barrier is touched first.

- signal: 2-class down / up, up = log(close[t + 48] / open[t + 1]) > 0, down = < 0 -- exactly the 057 model
  check's fwd_ret (research/model_check/core/frames.py) and what an entry at the next open held 48 bars earns.
  A bar without both prices (the frame's last 48 bars) or with an exactly zero return is UNKNOWN (-1): no loss,
  skipped by the validation metrics (mt2d's masking, _regime_state._MaskedOneHot), class weights on labelled rows.
- every other head, input and setting is mt2d's (inputs, stacked vx + trading inputs behind the stop-gradient,
  threshold 0.80, guards, exits). The network retrains, so mt2d's entries can move a little.

Why not up-weighting the barrier loss (the first option 3): the signal head has its own LSTM and its stacked inputs
are behind a stop-gradient, so its loss trains only its own parameters, and Adam's per-parameter normalisation
cancels a constant loss weight (only the shared global-norm clip couples heads).
"""

import sys
from pathlib import Path

import numpy as np
from pandas import DataFrame

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR
from _regime_state import UNKNOWN


class NNMT2_LR_RI_TBA_BT_DIR_RS(NNMT2_LR_RI_TBA_BT_DIR):
    SIGNAL_RET_H = 48
    MODEL_KEY_ATTRIBUTES = ("SIGNAL_RET_H",)

    def signal_labels(self, dataframe: DataFrame) -> np.ndarray:
        h = int(self.SIGNAL_RET_H)
        o = dataframe["open"].to_numpy(float)
        c = dataframe["close"].to_numpy(float)
        n = len(dataframe)
        r = np.full(n, np.nan)
        if n > h:
            r[: n - h] = np.log(c[h:] / o[1: n - h + 1])
        y = np.full(n, UNKNOWN, dtype=int)
        y[r > 0] = 1
        y[r < 0] = 0
        return y
