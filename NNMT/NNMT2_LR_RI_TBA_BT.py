# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up (user request 2026-11-01): NNMT2_LR_RI_TBA (signal head on the ATR triple barrier) with a BINARY
trading head that also feeds the signal head.

- trading: 2-class trade / no-trade from NNMT's gbb_path classes: trade = buy OR sell, no trade = hold
  (direction-free, like the vx heads; the signal head supplies the direction).
- signal inputs: the five vx heads' p(move) plus the trading head's p(trade), all behind the stop-gradient (the
  signal loss never reaches the trading head's LSTM).
- NNMT2's own entries: BUY where p(trade) >= prediction_threshold. Not direction-aware; the sizer arm
  (research/head_sizer/nnmt2b) reads the signal head only and its entries are the width book.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from Framework.BaseStrategy import TradingAction
from NNMT2_LR_RI_TBA import NNMT2_LR_RI_TBA


class NNMT2_LR_RI_TBA_BT(NNMT2_LR_RI_TBA):
    HEAD_SPECS = {**NNMT2_LR_RI_TBA.HEAD_SPECS,
                  "trading": {"classes": 2, "target": 1, "inputs": (), "horizon": None, "k": None},
                  "signal": {**NNMT2_LR_RI_TBA.HEAD_SPECS["signal"],
                             "inputs": (*NNMT2_LR_RI_TBA.HEAD_SPECS["signal"]["inputs"], "trading")}}
    HEAD_CLASSES = {**NNMT2_LR_RI_TBA.HEAD_CLASSES, "trading": ("notrade", "trade")}
    MODEL_KEY_METHODS = ("trading_labels",)

    def trading_labels(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, dtype=int) != int(TradingAction.HOLD)).astype(int)

    def _trading_actions(self, trading: np.ndarray, threshold: float) -> np.ndarray:
        self.print_probability_stats("Trading", "Trade", trading[:, 1], threshold)
        return np.where(trading[:, 1] >= threshold, int(TradingAction.BUY), int(TradingAction.HOLD))
