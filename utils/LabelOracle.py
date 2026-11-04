"""Label oracle (lookahead CEILING, never promotable): entries where the strategy's own training label is a genuine
BUY, everything else -- model exit signal, guards, stakes, exits, family tags -- exactly as the strategy runs.

Hooked at process_predictions (below EntryFrameworkMixin's get_entry_conditions wrapper, so its family tags and
gates still apply): the strategy's own process_predictions runs, then predict_buy is replaced by
label == BUY AND the unaugmented buy signal (get_train_buy_signals; NNNC/NNNC_Oracle.py's rule -- the training
augmentation dilates buys onto the two preceding bars, which an oracle must not enter on). Post-model: the model
is still loaded and its exit opinion kept, so the model key is the base's.
"""
import numpy as np

from Framework.BaseStrategy import TradingAction


class LabelOracleMixin:
    MODEL_KEY_METHODS_IGNORED = ("process_predictions", "_oracle_targets")

    def _oracle_targets(self, dataframe) -> np.ndarray:
        """The 3-class (sell / hold / buy) trading label; override where get_training_labels is not that."""
        labels = self.get_training_labels(dataframe)
        return np.asarray(labels["trading"] if isinstance(labels, dict) else labels)

    def process_predictions(self, dataframe, predictions):
        dataframe = super().process_predictions(dataframe, predictions)
        n = len(dataframe)
        pad = lambda a, fill: np.r_[np.full(n - len(a), fill), a] if len(a) < n else a[-n:]
        targets = pad(self._oracle_targets(dataframe), int(TradingAction.HOLD))
        raw = pad(np.asarray(self.get_train_buy_signals(dataframe), dtype=float), 0.0)
        dataframe["predict_buy"] = np.where((targets == int(TradingAction.BUY)) & (raw > 0.5), 1, 0)
        return dataframe
