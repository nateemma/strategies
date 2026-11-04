# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up arm (research/nnmt2/mt2tev/preregistration.json), mt2tev: MT2T's weights, entries ranked by the
expected value of a trade under the label's own barrier exits (BarrierExitMixin, as mt2tx; EVEntryMixin
alone keeps the base's exits -- NNMT2_LR_RI_TBE_EVO, mt2tevo):

    EV = p(hit) x w x (2 p(up | hit) - 1) - EV_COST,   w = SIGNAL_TBATR atr_scale x ATR14 / close  (the barrier)

(a timeout pays ~0, every trade pays the round-trip fee). BUY where EV >= prediction_threshold (per fold, picked by
research/nnmt2/mt2tev.py on the validation tail). Post-model: NNMT2_LR_RI_TBE's weights (key unchanged).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from freqtrade.strategy import DecimalParameter

from _barrier_exits import BarrierExitMixin
from Framework import TrainingSignals
from Framework.BaseStrategy import TradingAction
from NNMT2_LR_RI_TBE import NNMT2_LR_RI_TBE


def ev_score(p_hit, p_up, w, cost):
    return np.asarray(p_hit) * np.asarray(w) * (2.0 * np.asarray(p_up) - 1.0) - cost


class EVEntryMixin:
    MODEL_KEY_IGNORED = ("EV_COST", "_ev_frame")
    MODEL_KEY_METHODS_IGNORED = ("get_predictions", "_trading_actions", "_ev_score")
    EV_COST = 0.002  # 0.1% fee each side (config_wf; backtest gross - net = 0.199 pp)
    prediction_threshold = DecimalParameter(-1.0, 1.0, default=0.0, decimals=6, space="buy", load=True, optimize=False)
    _ev_frame = None

    def get_predictions(self, dataframe, classifier):
        self._ev_frame = dataframe
        return super().get_predictions(dataframe, classifier)

    def _ev_score(self, n: int) -> np.ndarray:
        """EV for the last n rows of the frame being predicted (predictions align to the frame's end)."""
        df = self._ev_frame
        tb = self.SIGNAL_TBATR
        w = tb["atr_scale"] * TrainingSignals._atr(df) / np.maximum(df["close"].to_numpy(float), 1e-12)
        w = np.maximum(w, tb.get("floor", 0.0))  # MT2F's floored barrier (NNMT2_LR_RI_TBF)
        return ev_score(self._head_probs["hit"][:, 1], self._head_probs["signal"][:, 1], w[len(w) - n:], self.EV_COST)

    def _trading_actions(self, trading, threshold):
        ev = self._ev_score(len(trading))
        return np.where(ev >= threshold, int(TradingAction.BUY), int(TradingAction.HOLD))


class NNMT2_LR_RI_TBE_EV(BarrierExitMixin, EVEntryMixin, NNMT2_LR_RI_TBE):
    pass
