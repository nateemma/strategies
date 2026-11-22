"""072: write the 10 pairs' Kraken 15m candles (USD, official OHLCVT archive members) as freqtrade feathers
<SYM>_USDT-15m.feather in user_data/data/kraken_priced (preregistration.json). Missing (no-trade) intervals are filled
as zero-volume bars at the previous close, as freqtrade fills binance.us.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.convert
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[3] / "data"
SRC = DATA / "external" / "kraken" / "ohlcvt15"
OUT = DATA / "kraken_priced"
PAIRS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT", "BTC", "ETH")
KRAKEN_NAME = {"BTC": "XBT"}          # Kraken calls bitcoin XBT; BTC/ETH feed the cross-asset inputs (raw8_xa), not the whitelist


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    man = {}
    for s in PAIRS:
        t = pd.read_csv(SRC / f"{KRAKEN_NAME.get(s, s)}USD_15.csv", header=None,
                        names=["ts", "open", "high", "low", "close", "volume", "trades"])
        t["date"] = pd.to_datetime(t.ts, unit="s", utc=True)
        t = t.drop_duplicates("date").set_index("date").sort_index()
        idx = pd.date_range(t.index[0], t.index[-1], freq="15min", tz="UTC")
        present = t.index
        t = t.reindex(idx)
        t["close"] = t["close"].ffill()
        for c in ("open", "high", "low"):
            t[c] = t[c].fillna(t["close"])
        t["volume"] = t["volume"].fillna(0.0)
        t = t.rename_axis("date").reset_index()[["date", "open", "high", "low", "close", "volume"]]
        p = OUT / f"{s}_USDT-15m.feather"
        t.to_feather(p)
        man[s] = {"bars": int(len(t)), "filled": int(len(t) - len(present)), "first": str(t.date.min()),
                  "last": str(t.date.max()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        print(s, man[s]["bars"], man[s]["filled"], man[s]["first"][:10], man[s]["last"][:10])
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
