"""066 post-hoc diagnostic (not pre-registered): the backtest fill (binance.us OPEN of the bar starting at T) vs the
recorded ask / mid at T, by Coinbase-gap decile, on the live1 forward window. Writes results/fill_parity.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xvenue.fill_parity
"""
import json
import sys

import numpy as np
import pandas as pd

from research.xvenue.screen import DATA, OUT, PAIRS
from research.xvenue.spread import Q, _cb, snapshots


def main() -> int:
    usdt = _cb("USDT-USD")
    usdt = usdt.reindex(pd.date_range(usdt.index.min(), usdt.index.max(), freq="15min")).ffill(limit=4)
    S = snapshots()
    parts = []
    for s in PAIRS:
        x = S[S.pair == s].set_index("T").sort_index()
        f = pd.read_feather(DATA / "binanceus" / f"{s}_USDT-15m.feather")
        f = f.set_index(pd.DatetimeIndex(pd.to_datetime(f["date"], utc=True)))
        cbp = _cb(f"{s}-USD")
        cb = cbp / usdt.reindex(cbp.index)
        bar = x.index - Q
        x["gap"] = np.log(cb.reindex(bar).to_numpy()) - np.log(f.close.reindex(bar).to_numpy())
        o = f.open.reindex(x.index).to_numpy()                      # backtest entry price for a signal on bar T-15m
        x["open_vs_mid_bp"] = (o / x.mid.to_numpy() - 1) * 1e4
        x["open_vs_ask_bp"] = x.open_vs_mid_bp - x.buy_bp           # negative = backtest fills cheaper than live
        parts.append(x.reset_index())
    X = pd.concat(parts).dropna(subset=["gap", "open_vs_mid_bp"])
    X["dec"] = pd.qcut(X.gap, 10, labels=False)
    out = {"n": int(len(X)), "by_gap_decile": X.groupby("dec").agg(
        gap_bp=("gap", lambda v: round(v.mean() * 1e4, 1)), open_vs_mid_bp=("open_vs_mid_bp", lambda v: round(v.mean(), 2)),
        open_vs_ask_bp=("open_vs_ask_bp", lambda v: round(v.mean(), 2)), n=("gap", "size")).to_dict("index")}
    (OUT / "fill_parity.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
