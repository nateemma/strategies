# pragma pylint: disable=C0103, C0114, C0115, C0116
# type: ignore

"""_har_features — the 13 causal multi-scale ("HAR-style") price-path features shared by 059's `har` input set
(research/fld/addendum_repr.py) and NNNC_HAR (the 058 harness provider), so the two cannot drift apart.

    ret_n      = log(close / close.shift(n)),            n in 1, 4, 16, 64, 256
    lrv_n      = log realised vol: log sqrt(sum of the last n squared 1-bar log returns), n in 4, 16, 64, 256
    lpark_n    = log Parkinson vol: log sqrt(mean over n bars of log(high/low)^2 / (4 ln 2)), n in 16, 64, 256
    rv16_256   = log(rv16 / (rv256 * sqrt(16 / 256)))   (short vs long vol, horizon-matched)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HAR_COLUMNS = ["ret_1", "ret_4", "ret_16", "ret_64", "ret_256", "lrv_4", "lrv_16", "lrv_64", "lrv_256",
               "lpark_16", "lpark_64", "lpark_256", "rv16_256"]


def har_columns(df: pd.DataFrame) -> dict:
    c, h, l = (df[k].astype(float) for k in ("close", "high", "low"))
    lc = np.log(c)
    r1 = lc.diff()
    out = {}
    for n in (1, 4, 16, 64, 256):
        out[f"ret_{n}"] = (lc - lc.shift(n)).to_numpy()
    rv = {}
    for n in (4, 16, 64, 256):
        rv[n] = np.sqrt((r1 ** 2).rolling(n, min_periods=n).sum())
        out[f"lrv_{n}"] = np.log(rv[n] + 1e-8).to_numpy()
    pk = np.log(h / l) ** 2 / (4 * np.log(2))
    for n in (16, 64, 256):
        out[f"lpark_{n}"] = np.log(np.sqrt(pk.rolling(n, min_periods=n).mean()) + 1e-8).to_numpy()
    out["rv16_256"] = np.log((rv[16] + 1e-8) / (rv[256] * np.sqrt(16 / 256) + 1e-8)).to_numpy()
    return out
