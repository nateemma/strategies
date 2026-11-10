"""046 T005: burst shares for capital neutrality (research.md R3) -> shares.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_sizer.shares

The share for fold f is the burst share of 045's E0 trades plus the recorded w_free trades of every
fold before f (expanding window; f00 = E0 alone). Each trade's flag is
dymi_period < 14 on its signal bar (open_date - 15 min), read from the 037 harvest cache; unmatched or NaN
counts as calm, as in the mixin. The E0 key gets 0.25 (fixed).
Reads no P&L.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.burst_sizer import common as C

COL = "base:dymi_period"


def flags(trades: pd.DataFrame) -> np.ndarray:
    """dymi_period[t] < 14 per trade row (columns pair, open_date); unmatched -> False."""
    from research.indicator_screen import harvest as H

    out = np.zeros(len(trades), bool)
    t = pd.to_datetime(trades["open_date"], utc=True) - pd.Timedelta(minutes=C.BAR_MIN)
    for pair, idx in trades.groupby("pair").indices.items():
        c = H.read_cache(pair, [COL])
        dates = pd.DatetimeIndex(pd.to_datetime(c["date"], utc=True))
        pos = dates.get_indexer(pd.DatetimeIndex(t.iloc[idx]))
        v = np.where(pos >= 0, c[COL].to_numpy(float)[np.maximum(pos, 0)], np.nan)
        out[idx] = np.nan_to_num(v, nan=float(C.BURST_PERIOD)) < C.BURST_PERIOD
    return out


def wf_trades() -> pd.DataFrame:
    from evaluation.pool import pool

    return pd.DataFrame(pool(C.plan("w_free"))["trades"])


def compute() -> dict:
    wf = wf_trades()
    wf["burst"] = flags(wf)
    voi = pd.read_feather(C.VOI_TRADES)
    e0 = voi[voi["era"] == "E0"]
    e0_share = float(flags(e0).mean())
    keys = {f["fold_id"]: f["train_timerange"] for f in C.plan("w_free")["folds"]}
    per_fold = {f: {"n": int((wf.fold_id == f).sum()), "n_burst": int(wf.loc[wf.fold_id == f, "burst"].sum())}
                for f in C.FOLDS}
    n, nb, shares = len(e0), int(flags(e0).sum()), {}
    for f in C.FOLDS:                       # expanding: E0 + every earlier fold (causal, stable at small n)
        shares[keys[f]] = round(nb / n, 6)
        n, nb = n + per_fold[f]["n"], nb + per_fold[f]["n_burst"]
    shares_y22 = {**shares, C.E0_KEY: C.E0_SHARE_FIXED}
    return {"rule": "share(fold f) = burst share of 045 E0 trades + recorded w_free trades of folds < f (expanding); "
                    f"E0 key {C.E0_KEY} fixed {C.E0_SHARE_FIXED}",
            "e0_045": {"n": int(len(e0)), "n_burst": int(flags(e0).sum()), "share": round(e0_share, 6)},
            "per_fold": per_fold, "pooled_wf_share": round(float(wf["burst"].mean()), 6),
            "BURST_SHARES": shares, "BURST_SHARES_Y22": shares_y22}


def main() -> int:
    out = compute()
    C.write_json(C.SHARES, out)
    print({k: v for k, v in out.items() if k in ("e0_045", "pooled_wf_share")}, f"-> {C.SHARES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
