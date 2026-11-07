# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""NNMT2 (specs/041-nnmt2-stacked-signal): a variant of NNMTStrategy whose heads are declared in HEAD_SPECS.

  trading   3-class, NNMT's label (gbb_path via get_trading_classes) -- unchanged, and the head the entries use
  vx8..vx192 2-class move / no-move: the price path's max excursion over the next H bars >= k_H x ATR(14)% at t
            (NNMT/_vx_labels.py; k_H from research/vx_heads/stage0.json)
  signal    3-class, 034's path-aware triple barrier (horizon 48; buy +2% before -5%, sell -2% before +5%; sell
            wins), decoding its own encoding plus the five p(move) behind a stop-gradient

Every head has its own LSTM (ClassifierTypeMLX.LSTM_HEADS). Entries come from the trading head through NNMT's own
process_predictions; NNMT's auxiliary-task columns (%regime ... %profit) are written as their NEUTRAL classes, so
the model-prediction bailout and the task filters have nothing to act on (task filters are refused outright).
Mixed in FIRST over a concrete NNMT class (NNMT2_LR_RI), so inputs, scalers, guards and exits are that class's."""

import logging
import sys
from pathlib import Path

import numpy as np
from pandas import DataFrame

sys.path.append(str(Path(__file__).parent))

import _vx_labels as V
from Framework.BaseStrategy import FlowDirection, MarketRegime, MomentumDirection, RiskLevel, TradingAction
from Framework.TrainingSignals import labels_triple_barrier, labels_triple_barrier_sell
from GANs.GANType import GANType
from NNMTStrategy import NNMTStrategy, ProfitDirection

log = logging.getLogger(__name__)


def _vx(h: int, k: float) -> dict:
    return {"classes": 2, "target": 1, "inputs": (), "horizon": h, "k": k}


class NNMT2Strategy(NNMTStrategy):
    ENTRY_SCORE = "p_trading_trade"  # 042: the score-table column of this model's entry score
    #: head -> spec, in model output order (data-model.md). k_H from research/vx_heads/stage0.json.
    HEAD_SPECS = {
        "trading": {"classes": 3, "target": 2, "inputs": (), "horizon": None, "k": None},
        "vx8": _vx(8, 2.9697),
        "vx16": _vx(16, 4.405),
        "vx48": _vx(48, 8.096),
        "vx96": _vx(96, 11.7736),
        "vx192": _vx(192, 17.136),
        "signal": {"classes": 3, "target": 2, "inputs": ("vx8", "vx16", "vx48", "vx96", "vx192"),
                   "horizon": 48, "k": None},
    }
    #: 034's TB candidate (research/label_screen/candidates.py): buy +2% before -5% (min_gain 0.02), sell -2% before +5%
    SIGNAL_TB = {"horizon": 48, "buy_pt": 0.02, "buy_sl": 0.05, "buy_min_gain": 0.02, "sell_pt": 0.05, "sell_sl": 0.02}

    # merged from the parent's (merge-from-parent); the trainer normalises over HEAD_SPECS' heads only
    _CLASSIFIER_TASK_WEIGHTS = {**(getattr(NNMTStrategy, "_CLASSIFIER_TASK_WEIGHTS", None) or {}),
                                "trading": 1.0, "signal": 1.0,
                                "vx8": 0.25, "vx16": 0.25, "vx48": 0.25, "vx96": 0.25, "vx192": 0.25}
    MONITOR_KEY = "val_signal_mcc"

    HEAD_CLASSES = {**{h: ("nomove", "move") for h in ("vx8", "vx16", "vx48", "vx96", "vx192")},
                    "signal": ("sell", "hold", "buy")}

    # MONITOR_KEY picks the checkpoint epoch, so it shapes the kept weights: keyed
    MODEL_KEY_ATTRIBUTES = ("HEAD_SPECS", "SIGNAL_TB", "MONITOR_KEY")
    MODEL_KEY_METHODS = ("get_training_labels", "get_class_weights", "get_training_class_weights",
                         "_task_num_classes")

    # -----------
    # labels

    def _task_num_classes(self, task: str) -> int:
        return int(self.HEAD_SPECS[task]["classes"])

    def signal_labels(self, dataframe: DataFrame) -> np.ndarray:
        """034's triple barrier on the frame's closes: 2 buy, 0 sell (wins where both fire), 1 hold."""
        tb = self.SIGNAL_TB
        buy = labels_triple_barrier(dataframe, horizon=tb["horizon"], pt=tb["buy_pt"], sl=tb["buy_sl"],
                                    min_gain=tb["buy_min_gain"]).to_numpy() > 0.5
        sell = labels_triple_barrier_sell(dataframe, horizon=tb["horizon"], pt=tb["sell_pt"],
                                          sl=tb["sell_sl"]).to_numpy() > 0.5
        y = np.full(len(dataframe), int(TradingAction.HOLD), dtype=int)
        y[buy] = int(TradingAction.BUY)
        y[sell] = int(TradingAction.SELL)
        return y

    def get_training_labels(self, dataframe: DataFrame):
        # NNMT's own labels first: the trading label is built from NNMT's auxiliary targets (FR-002)
        parent = super().get_training_labels(dataframe)
        n = len(parent["trading"])
        off = len(dataframe) - n
        frame = dataframe.iloc[off:]
        hi, lo, cl = (frame[c].to_numpy(float) for c in ("high", "low", "close"))
        labels = {}
        for head, spec in self.HEAD_SPECS.items():
            if head == "trading":
                y = self.trading_labels(np.asarray(parent["trading"], dtype=int))
            elif head == "signal":
                y = self.signal_labels(frame.reset_index(drop=True))
            else:
                vx = V.vx_label(hi, lo, cl, int(spec["horizon"]), float(spec["k"]))
                y = (vx == 1.0).astype(int)  # NaN (no future bars in the frame) -> no move
            labels[head] = y
        self.class_weights = {h: self.get_class_weights(y, self._task_num_classes(h)) for h, y in labels.items()}
        for head in self.HEAD_SPECS:
            if head != "trading":
                self.dbg_curr_df.loc[off:, f"%train_{head}"] = labels[head]
        return labels

    def trading_labels(self, y: np.ndarray) -> np.ndarray:
        """The trading head's label from NNMT's gbb_path classes (sell / hold / buy). Identity here; a variant
        that redefines it must key it (MODEL_KEY_METHODS)."""
        return y

    def get_class_weights(self, category_array, n_classes: int = 3):
        """NNMTStrategy's balanced weights over the classes PRESENT, indexed over n_classes (identical to the
        parent's when every class is present; the parent sizes its array by the number present)."""
        counts = np.bincount(np.asarray(category_array, dtype=int), minlength=n_classes).astype(float)
        present = counts > 0
        w = np.zeros(n_classes)
        w[present] = counts.sum() / (present.sum() * counts[present])
        return w / w.sum()

    def get_training_class_weights(self, train_labels=None, validation_labels=None):
        """Per head, weights over that head's own class count (NNMT's version is fixed at 3: a binary head would
        get a 3-element focal alpha)."""
        if isinstance(train_labels, dict):
            print("    Calculating class weights from training labels (per-head class counts)...")
            self.class_weights = {}
            for task, one_hot in train_labels.items():
                idx = np.asarray(one_hot).argmax(axis=1)
                n = self._task_num_classes(task)
                counts = np.bincount(idx, minlength=n)
                print(f"      {task} distribution: {counts} " + str([f"{c / len(idx) * 100:.1f}%" for c in counts]))
                self.class_weights[task] = self.get_class_weights(idx, n)
        return self.class_weights

    # -----------
    # training controls

    def _apply_classifier_overrides(self, clf) -> None:
        super()._apply_classifier_overrides(clf)
        if clf is None:
            return
        if self.gan_type != GANType.NONE and getattr(self, "gan_augment", False):
            raise ValueError("NNMT2 refuses multi-task GAN augmentation: the GANs condition on NNMT's six tasks")
        clf.task_names = tuple(self.HEAD_SPECS)
        clf.task_classes = {h: int(s["classes"]) for h, s in self.HEAD_SPECS.items()}
        clf.task_target_class = {h: int(s["target"]) for h, s in self.HEAD_SPECS.items()}
        clf.head_specs = {h: dict(s) for h, s in self.HEAD_SPECS.items()}
        clf.monitor_key = self.MONITOR_KEY

    # -----------
    # inference: the trading head through NNMT's own threshold and process_predictions

    def get_predictions(self, dataframe: DataFrame, classifier):
        n = len(dataframe)
        neutral = {"regime": int(MarketRegime.SIDEWAYS), "risk": int(RiskLevel.NORMAL),
                   "momentum": int(MomentumDirection.STABLE), "flow": int(FlowDirection.NEUTRAL),
                   "profit": int(ProfitDirection.NEUTRAL)}
        if classifier is None:
            raise Exception("No classifier for predictions")
        df_norm = self.scale_dataframe(dataframe)
        tensor = self.dataframeUtils.df_to_tensor(df_norm, self.seq_len, method=0)
        preds = classifier.predict(tensor)
        probs = {h: np.nan_to_num(np.asarray(preds[h]), nan=0.0, posinf=0.0, neginf=0.0) for h in self.HEAD_SPECS}
        self._head_probs = probs
        out = {"trading": self._trading_actions(probs["trading"], self.prediction_threshold.value)}
        m = len(out["trading"])
        for task, cls in neutral.items():
            out[task] = np.full(m, cls, dtype=int)
        if n < m:
            log.warning(f"NNMT2: {m} predictions for {n} rows")
        return out

    def _trading_actions(self, trading: np.ndarray, threshold: float) -> np.ndarray:
        """NNMT2's own entries from the trading head's probabilities (sell / hold / buy)."""
        self.print_probability_stats("Trading", "Buy", trading[:, TradingAction.BUY], threshold)
        return self.argmax_with_threshold(trading, threshold=threshold, default_class=TradingAction.HOLD)

    def process_predictions(self, dataframe: DataFrame, predictions):
        if self.apply_task_filters.value:
            raise ValueError("NNMT2 has no regime/profit/momentum/flow heads: apply_task_filters must be off")
        return super().process_predictions(dataframe, predictions)
