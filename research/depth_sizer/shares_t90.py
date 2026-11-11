"""054 amendment 2: trailing 90-day shares (s_d, s_b, s_bd) at every 15m bar close, from w_free_b150w entries
opened in [T - 90 d, T) (flags only, no P&L) -> results/shares_t90.feather (+ shares_t90.json summary).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.shares_t90

Fewer than MIN trades in the window -> the fallback (0.25, 0.25, 0.0625).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.depth_sizer import common as C
from research.depth_sizer import shares as S

DAYS, MIN = 90, 10
FALLBACK = (0.25, 0.25, 0.0625)
OUT = C.HERE / "results" / "shares_t90.feather"


def series(t: pd.DataFrame, d: np.ndarray, b: np.ndarray, grid: pd.DatetimeIndex) -> pd.DataFrame:
    o = np.argsort(t.open_date.to_numpy())
    od = t.open_date.dt.tz_convert(None).to_numpy("datetime64[ns]")[o]
    cs = [np.concatenate([[0], np.cumsum(x[o].astype(float))]) for x in (d, b, d & b)]
    g = grid.tz_convert(None).to_numpy("datetime64[ns]")
    hi = np.searchsorted(od, g, side="left")                      # opened strictly before T
    lo = np.searchsorted(od, g - np.timedelta64(DAYS, "D"), side="left")
    n = hi - lo
    out = {k: np.where(n >= MIN, (c[hi] - c[lo]) / np.maximum(n, 1), fb)
           for k, c, fb in zip(("s_d", "s_b", "s_bd"), cs, FALLBACK)}
    return pd.DataFrame({"date": grid, **out, "n": n})


def main() -> int:
    t = S.control()
    d, b = S.flags(t)
    grid = pd.date_range("2021-01-01", "2026-09-08", freq="15min", tz="UTC")   # covers warm-up candles (fallback)
    s = series(t, d, b, grid)
    OUT.parent.mkdir(exist_ok=True)
    s.to_feather(OUT)
    C.write_json(C.HERE / "shares_t90.json", {"sha256": C.sha256(OUT), "feature_sha256": C.sha256(C.FEATURE),
                                               "fallback_share_of_bars": round(float((s.n < MIN).mean()), 4),
                                               "s_d_quantiles": s.s_d.quantile([.1, .5, .9]).round(3).tolist()})
    print(s.describe().round(3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
