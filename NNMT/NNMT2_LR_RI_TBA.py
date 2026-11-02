# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up (user request 2026-11-01): NNMT2_LR_RI with the signal head trained on 037's ATR triple barrier
(`label:tbatr_buy`, research/tb_model) instead of 034's fixed-% barrier. Every other head, input and setting is
NNMT2_LR_RI's.

Signal classes on the framework's labelers, symmetric +-ATR_SCALE x ATR(14)/close barriers within HORIZON bars, no
%-floor (min_gain / min_loss None): BUY = upper barrier first, SELL = lower barrier first, HOLD = timeout or same-bar
tie. BUY equals the 037 cache's tbatr_buy == 1, SELL its == 0 (research/nnmt2/instrument_tba.py)."""

import sys
from pathlib import Path

import numpy as np
from pandas import DataFrame

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from Framework.BaseStrategy import TradingAction
from Framework.TrainingSignals import labels_triple_barrier, labels_triple_barrier_sell
from NNMT2_LR_RI import NNMT2_LR_RI


class NNMT2_LR_RI_TBA(NNMT2_LR_RI):
    SIGNAL_TBATR = {"horizon": 48, "atr_scale": 4.0}
    MODEL_KEY_ATTRIBUTES = ("SIGNAL_TBATR",)
    MODEL_KEY_METHODS = ("signal_labels",)

    def signal_labels(self, dataframe: DataFrame) -> np.ndarray:
        tb = self.SIGNAL_TBATR
        kw = {"horizon": tb["horizon"], "pt": 1e-9, "sl": 1e-9, "atr_scale": tb["atr_scale"]}
        up = labels_triple_barrier(dataframe, min_gain=None, **kw).to_numpy() > 0.5
        dn = labels_triple_barrier_sell(dataframe, min_loss=None, **kw).to_numpy() > 0.5
        y = np.full(len(dataframe), int(TradingAction.HOLD), dtype=int)
        y[up] = int(TradingAction.BUY)
        y[dn & ~up] = int(TradingAction.SELL)
        return y
