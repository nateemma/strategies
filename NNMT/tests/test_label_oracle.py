"""utils/LabelOracle.py: predict_buy = genuine label BUY (label BUY AND unaugmented buy), everything else kept."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
if str(STRAT) not in sys.path:
    sys.path.insert(0, str(STRAT))

from utils.LabelOracle import LabelOracleMixin  # noqa: E402


class _Base:
    def process_predictions(self, df, predictions):
        df["predict_buy"], df["predict_sell"] = 1, predictions
        return df

    def get_training_labels(self, df):
        return np.array([2, 2, 1, 0, 2])          # short at the head (n = 6): padded with HOLD

    def get_train_buy_signals(self, df):
        return np.array([1, 0, 1, 0, 0, 1.0])     # raw buy; bar 2 is a dilated (augmented) label buy


class _Ora(LabelOracleMixin, _Base):
    pass


def test_oracle_replaces_only_predict_buy():
    df = _Ora().process_predictions(pd.DataFrame({"x": range(6)}), np.array([0, 1, 0, 0, 1, 0]))
    # padded targets [1, 2, 2, 1, 0, 2] AND raw [1, 0, 1, 0, 0, 1] -> buys at bars 2 and 5 only
    assert df["predict_buy"].tolist() == [0, 0, 1, 0, 0, 1]
    assert df["predict_sell"].tolist() == [0, 1, 0, 0, 1, 0]
