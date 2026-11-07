# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""The rate cap on NNNC (research/rules_sandbox/nnnc_first_uses.json): NNMT/_bear_fixes.py's fix 1, on p_buy.

Entry also needs p_buy >= the (1 - r) quantile of the pair's own p_buy over the previous RC_WINDOW bars (min
RC_MIN_PERIODS, else no cap). r = the share of this model's validation-tail bars at or above its threshold
(research/bear2022/fix_rates.json, keyed by MODEL_TRAIN_TIMERANGE; research/rules_sandbox/nnnc_rates.py), times
RC_RATE_SCALE. Post-model and only tightens. Not in utils/EntryFramework.py: that waits for a pass and the user's decision.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RATES = Path(__file__).resolve().parents[1] / "research" / "bear2022" / "fix_rates.json"


def rolling_cap(p: np.ndarray, rate: float, window: int, min_periods: int) -> np.ndarray:
    """(1 - rate) quantile of p over the previous `window` values (NaN until min_periods)."""
    return pd.Series(p).rolling(window, min_periods=min_periods).quantile(1.0 - rate).shift(1).to_numpy()


class RateCapMixin:
    RC_WINDOW = 2880  # 30 days of 15m bars
    RC_MIN_PERIODS = 672  # 7 days
    RC_RATE_SCALE = 1.0
    RC_RATES_KEY = None  # fix_rates.json section; None -> "rates_aro" (seed 1) / "rates_aro_sN"
    MODEL_KEY_IGNORED = ("RC_WINDOW", "RC_MIN_PERIODS", "RC_RATE_SCALE", "RC_RATES_KEY")
    MODEL_KEY_METHODS_IGNORED = ("process_predictions", "_rc_rate")

    def _rc_rate(self) -> float:
        seed = int(getattr(self, "MODEL_SEED", 1) or 1)
        section = self.RC_RATES_KEY or ("rates_aro" if seed == 1 else f"rates_aro_s{seed}")
        rates = json.loads(RATES.read_text()).get(section, {})
        key = getattr(self, "MODEL_TRAIN_TIMERANGE", None)
        if key not in rates:
            raise KeyError(f"{type(self).__name__}: no rate for MODEL_TRAIN_TIMERANGE {key!r} in {section} of {RATES}")
        return float(rates[key]["rate"]) * float(self.RC_RATE_SCALE)

    def process_predictions(self, dataframe, predictions):
        dataframe = super().process_predictions(dataframe, predictions)
        p = dataframe["%predict_prob_buy"].to_numpy(float)
        cap = rolling_cap(p, self._rc_rate(), self.RC_WINDOW, self.RC_MIN_PERIODS)
        buy = dataframe["predict_buy"].to_numpy() > 0
        veto = np.isfinite(cap) & ~(p >= cap) & buy
        dataframe.loc[veto, "predict_buy"] = 0
        print(f"    rate cap {self.curr_pair}: vetoed {int(veto.sum())} of {int(buy.sum())} buy bars")
        return dataframe
