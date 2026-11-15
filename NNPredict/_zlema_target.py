# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""056: NNPredict training target on a ZLEMA-smoothed (or raw) close, at its own horizon.

    labels[i] = clip((s[i+H] - s[i]) / s[i] / atr_pct[i+H], +-cap) / cap,   s = ZLEMA_n(close) or close (n = 0)

The same formulation, ATR scaling and cap as NNPredictStrategy's "point" target; only the series and the horizon
differ. HORIZON (which also shapes the recent_gain / current_gain inputs) is untouched, so the inputs equal the
default model's. ZLEMA is causal (utils/TrendOracleSignals.zlema); the lookahead is only in the label, as for any
forward target. Both attributes shape the weights (model key).
"""

import numpy as np
import pandas as pd

from utils.TrendOracleSignals import zlema


class ZlemaTargetMixin:
    TARGET_ZLEMA_SPAN: int = 0   # 0 = raw close
    TARGET_H: int = 16
    MODEL_KEY_ATTRIBUTES = ("TARGET_ZLEMA_SPAN", "TARGET_H")

    def get_training_labels(self, dataframe):
        close = dataframe["close"].astype(float)
        n, h = int(self.TARGET_ZLEMA_SPAN), int(self.TARGET_H)
        s = zlema(close, n) if n else close
        atr_pct = np.maximum(pd.Series(dataframe.get("atr_pct", pd.Series(np.zeros(len(close)))))
                             .fillna(0.0).to_numpy(dtype=np.float64), self.atr_floor)
        fut = s.shift(-h).to_numpy(dtype=np.float64)
        now = s.to_numpy(dtype=np.float64)
        atr_end = pd.Series(atr_pct).shift(-h).to_numpy(dtype=np.float64)
        gain = np.nan_to_num((fut - now) / now / atr_end, nan=0.0, posinf=0.0, neginf=0.0)
        cap = float(max(self.target_max_gain, self.target_max_loss))
        labels = (np.clip(gain, -cap, cap) / cap).astype(np.float32)
        self.dbg_curr_df = dataframe
        self.dbg_curr_df["%train_gain"] = labels
        return labels
