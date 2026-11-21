# pragma pylint: disable=C0103, C0114, C0115, C0116
# type: ignore

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from pandas import DataFrame

from NNNC_ForwardMAE_Raw import NNNC_ForwardMAE_Raw
from _har_features import HAR_COLUMNS, har_columns


class NNNC_HAR(NNNC_ForwardMAE_Raw):
    """HARNESS-ONLY input provider (058 research/flh, input set `har`): the 13 multi-scale price-path columns of
    059 addendum 1 (NNNC/_har_features.py) instead of raw8. 059 found them +.035/+.046 volatility AUC over raw8 in
    both eras (research/fld/results/vs_raw8_*.json).

    The harness fits its own per-fold scaler, so this class never fits or saves a global scaler: scale_dataframe
    only filters to the model columns (no unrecorded fit span, XI 1.2.0). Do NOT backtest or train it in freqtrade
    as is -- that needs a scaler with a recorded fit span first.
    """

    include_list = list(HAR_COLUMNS)
    main_scaler_name = "main_scaler_har_UNUSED"

    def add_additional_indicators(self, dataframe: DataFrame) -> DataFrame:
        dataframe = super().add_additional_indicators(dataframe)
        for c, v in har_columns(dataframe).items():
            dataframe[c] = v
        return dataframe

    def scale_dataframe(self, dataframe: DataFrame):
        return self.clean_for_tensor(dataframe)
