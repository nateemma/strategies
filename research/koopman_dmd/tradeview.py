"""050: series values at each width-book trade's signal bar (warm-up -> NaN), plus true k-bar forward returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

import utils.StateFilters as SF
from research.koopman_dmd import common as C


def at_trades(tr: pd.DataFrame, cols, pair_override: str | None = None, ks=(4, 16, 48)) -> pd.DataFrame:
    out = pd.DataFrame(index=tr.index, columns=list(cols) + [f"fwd_{k}" for k in ks], dtype=float)
    groups = [(pair_override, tr)] if pair_override else [(p.split("/")[0], g) for p, g in tr.groupby("pair")]
    for p, g in groups:
        s = pd.read_feather(C.SERIES / f"{p}.feather")
        dates = pd.DatetimeIndex(pd.to_datetime(s["date"], utc=True))
        pos = dates.get_indexer(pd.DatetimeIndex(pd.to_datetime(g["t"], utc=True)))
        ok = pos >= 0
        warm = s["warmup"].to_numpy(bool)
        bars = SF.bar_index(s["date"])
        lc = np.log(s["close"].to_numpy(float))
        for c in cols:
            v = np.full(len(g), np.nan)
            x = s[c].to_numpy(float)
            v[ok] = np.where(warm[pos[ok]], np.nan, x[pos[ok]])
            out.loc[g.index, c] = v
        if pair_override is None:
            for k in ks:
                v = np.full(len(g), np.nan)
                pp = pos[ok]
                good = (pp + k < len(s))
                q = np.where(good, pp + k, 0)
                cont = good & (bars[q] - bars[pp] == k)
                v[np.where(ok)[0][cont]] = lc[q[cont]] - lc[pp[cont]]
                out.loc[g.index, f"fwd_{k}"] = v
    return out
