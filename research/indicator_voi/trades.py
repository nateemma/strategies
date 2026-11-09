"""045 T004: the width book's trades (044 off arm) with net5/net15, signal bar and time order.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.trades
"""
from __future__ import annotations

import sys

import pandas as pd

from research.indicator_voi import common as C
from research.width_oracle import cells as CL


def load() -> pd.DataFrame:
    t, missing = CL.trades("off")
    if missing:
        raise SystemExit(f"REFUSED (exit 5): 044 off windows missing {missing}")
    t = t.copy()
    t["open_date"] = pd.to_datetime(t["open_date"], utc=True)
    t["t"] = t["open_date"] - pd.Timedelta(minutes=15)
    for bps in C.BPS:
        t[f"net{int(bps)}"] = t["profit_abs"].astype(float) - t["stake_amount"].astype(float) * 2 * bps / 1e4
    t["era_ord"] = t["era"].map({e: i for i, e in enumerate(C.ERAS)})
    t = t.sort_values(["era_ord", "open_date", "pair"]).reset_index(drop=True)
    t["tid"] = range(len(t))
    return t[["tid", "pair", "window", "era", "open_date", "t", "net5", "net15", "profit_abs", "stake_amount"]]


def main() -> int:
    t = load()
    print(t.groupby("era").agg(n=("tid", "size"), net5=("net5", "sum")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
