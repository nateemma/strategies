"""073 A6 (preregistration_phaseA.json): the 063 cross-venue lead-lag screen with KRAKEN in place of binance.us.

research/xvenue/screen.py is run unchanged except that its US-venue loader reads the Kraken candles (close) and the
Kraken archive's per-bar trade count, and it writes to research/venue_kraken/results_gap/. Global prices: the 035
global_spot archives already on disk (no new download; no Binance API).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.gap
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data"


def load_kraken(sym: str) -> pd.DataFrame:
    from research.venue_kraken.convert import KRAKEN_NAME

    f = pd.read_feather(DATA / "kraken_priced" / f"{sym}_USDT-15m.feather")
    f["date"] = pd.to_datetime(f["date"], utc=True)
    a = pd.read_csv(DATA / "external" / "kraken" / "ohlcvt15" / f"{KRAKEN_NAME.get(sym, sym)}USD_15.csv", header=None,
                    names=["ts", "open", "high", "low", "close", "volume", "trades"])
    tc = pd.Series(a.trades.to_numpy(), index=pd.to_datetime(a.ts, unit="s", utc=True))
    f = f.set_index("date")
    f["trades"] = tc.reindex(f.index).fillna(0).astype(int)
    return f[["close", "trades"]]


def main() -> int:
    import research.xvenue.screen as S

    S.load_us = load_kraken
    S.OUT = HERE / "results_gap"
    return S.main()


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "evaluation")]
    sys.exit(main())
