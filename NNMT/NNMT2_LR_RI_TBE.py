# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""041 follow-up (user request 2026-11-03): NNMT2 with TRIPLE-BARRIER ENTRIES (MT2T). The hypothesis: entries from
triple-barrier labels beat entries from gbb_path, once the barrier is split into two binary heads instead of one
tri-state head.

Barrier: +-4 x ATR(14)/close within 48 bars (SIGNAL_TBATR, the 037 label:tbatr_buy barrier).
- hit     2-class nohit / hit: a barrier (either) is reached within 48 bars; 0 = timeout. Inputs: the five vx heads.
- signal  2-class down / up given a hit: NNMT2_LR_RI_TBA_BT_DIR's (MT2D) head unchanged -- timeouts masked (no loss,
          out of the val MCC); inputs the five vx heads + the trading head's p(trade) (user decision 2026-11-03:
          the gbb "will it move" signal helps the direction head, MT2D vs MT2E +2.7 pp).
- trading the binary gbb trade / no-trade head (MT2B's), trained only by its own label (stop-gradient); an input to
          signal but NOT to hit, so "will it reach a barrier" comes from the barrier label alone.
- entries: BUY where p(hit) x p(up | hit) = P(upper barrier first) >= prediction_threshold. The threshold is picked
  per fold (research/nnmt2/pick_mt2t.py), not the inherited 0.80 (ARO operating point).
- checkpoint epoch: val_signal_mcc, as MT2D (the hit head is kept at the direction head's best epoch).
Guards, exits and inputs are NNMT2_LR_RI's.
"""

import sys
from pathlib import Path

import numpy as np
from pandas import DataFrame

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from freqtrade.strategy import DecimalParameter

from Framework.BaseStrategy import TradingAction
from Framework.TrainingSignals import labels_triple_barrier, labels_triple_barrier_sell
from NNMT2_LR_RI_TBA_BT_DIR import NNMT2_LR_RI_TBA_BT_DIR

_VX = ("vx8", "vx16", "vx48", "vx96", "vx192")


class NNMT2_LR_RI_TBE(NNMT2_LR_RI_TBA_BT_DIR):
    HEAD_SPECS = {**{h: s for h, s in NNMT2_LR_RI_TBA_BT_DIR.HEAD_SPECS.items() if h != "signal"},
                  "hit": {"classes": 2, "target": 1, "inputs": _VX, "horizon": 48, "k": None},
                  "signal": NNMT2_LR_RI_TBA_BT_DIR.HEAD_SPECS["signal"]}
    HEAD_CLASSES = {**NNMT2_LR_RI_TBA_BT_DIR.HEAD_CLASSES, "hit": ("nohit", "hit")}
    _CLASSIFIER_TASK_WEIGHTS = {**NNMT2_LR_RI_TBA_BT_DIR._CLASSIFIER_TASK_WEIGHTS, "hit": 1.0}
    MODEL_KEY_METHODS = ("hit_labels", "get_training_labels")
    # the per-fold pick is 4 dp (research/nnmt2/pick_mt2t.py); the base parameter's decimals=2 would round it
    prediction_threshold = DecimalParameter(0.2, 0.9, default=0.5, decimals=4, space="buy", load=True, optimize=False)

    def hit_labels(self, dataframe: DataFrame) -> np.ndarray:
        """1 where either barrier is reached within the horizon (the signal label's up | down), else 0."""
        tb = self.SIGNAL_TBATR
        kw = {"horizon": tb["horizon"], "pt": 1e-9, "sl": 1e-9, "atr_scale": tb["atr_scale"]}
        up = labels_triple_barrier(dataframe, min_gain=None, **kw).to_numpy() > 0.5
        dn = labels_triple_barrier_sell(dataframe, min_loss=None, **kw).to_numpy() > 0.5
        return (up | dn).astype(int)

    def get_training_labels(self, dataframe: DataFrame):
        """The parent's, with the hit head's label replaced (the base loop treats a non-trading, non-signal head as
        a vx head; k None -> the vx label is skipped here)."""
        specs = self.HEAD_SPECS
        self.HEAD_SPECS = {h: s for h, s in specs.items() if h != "hit"}  # instance shadow for the base loop only
        try:
            labels = super().get_training_labels(dataframe)
        finally:
            del self.HEAD_SPECS
        off = len(dataframe) - len(labels["trading"])
        y = self.hit_labels(dataframe.iloc[off:].reset_index(drop=True))
        labels = {h: (y if h == "hit" else labels[h]) for h in specs}
        self.class_weights["hit"] = self.get_class_weights(y, 2)
        self.dbg_curr_df.loc[off:, "%train_hit"] = y
        return labels

    def _trading_actions(self, trading: np.ndarray, threshold: float) -> np.ndarray:
        p = self._head_probs
        score = p["hit"][:, 1] * p["signal"][:, 1]
        self.print_probability_stats("Barrier", "UpFirst", score, threshold)
        return np.where(score >= threshold, int(TradingAction.BUY), int(TradingAction.HOLD))
