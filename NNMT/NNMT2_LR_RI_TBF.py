# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up (user request 2026-11-03, research/nnmt2/mt2f/preregistration.json): MT2T with a FLOORED barrier
(MT2F). MT2T's barrier is 4 x ATR(14)/close, so its heads learned mostly calm bars (mt2tr entries: median barrier
0.83%, under ~4 round-trip costs); here every barrier is at least BARRIER_FLOOR:

    upper / lower = close[t] x (1 +/- max(floor, 4 x ATR14[t] / close[t])),  first close past either within 48 bars

(the framework labelers' own pt / sl floor). Both barrier heads take it: hit (either barrier reached) and signal (up /
down given a hit, timeouts masked). Every other head, input, setting and the entry rule are NNMT2_LR_RI_TBE's.
SIGNAL_TBATR carries the floor, so BarrierExitMixin / EVEntryMixin trade the same barrier.
"""

import sys
from pathlib import Path

import numpy as np
from pandas import DataFrame

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from Framework.TrainingSignals import labels_triple_barrier, labels_triple_barrier_sell
from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE
from _regime_state import UNKNOWN


class NNMT2_LR_RI_TBF(NNMT2_LR_RI_TBE):
    SIGNAL_TBATR = {**NNMT2_LR_RI_TBE.SIGNAL_TBATR, "floor": 0.02}  # 10 x the 0.2% round trip
    MODEL_KEY_METHODS = ("_barrier_first", "signal_labels", "hit_labels")

    def _barrier_first(self, dataframe: DataFrame):
        """(up first, down first) on the floored barrier."""
        tb = self.SIGNAL_TBATR
        kw = {"horizon": tb["horizon"], "pt": tb["floor"], "sl": tb["floor"], "atr_scale": tb["atr_scale"]}
        up = labels_triple_barrier(dataframe, min_gain=None, **kw).to_numpy() > 0.5
        dn = labels_triple_barrier_sell(dataframe, min_loss=None, **kw).to_numpy() > 0.5
        return up, dn

    def signal_labels(self, dataframe: DataFrame) -> np.ndarray:
        up, dn = self._barrier_first(dataframe)
        y = np.full(len(dataframe), UNKNOWN, dtype=int)
        y[up] = 1
        y[dn & ~up] = 0
        return y

    def hit_labels(self, dataframe: DataFrame) -> np.ndarray:
        up, dn = self._barrier_first(dataframe)
        return (up | dn).astype(int)
