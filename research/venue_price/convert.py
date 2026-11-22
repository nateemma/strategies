"""071: write the 10 pairs' Coinbase 15m candles (USD) as freqtrade feathers <SYM>_USDT-15m.feather in
user_data/data/coinbase_priced (preregistration.json). Base + _ext files from research/xvenue/fetch_coinbase.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_price.convert
"""
from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd

from research.xvenue.screen import DATA, PAIRS

CB = DATA / "external" / "coinbase"
OUT = DATA / "coinbase_priced"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    man = {}
    for s in PAIRS:
        parts = [pd.read_feather(CB / f"{s}-USD.feather")]
        if (CB / f"{s}-USD_ext.feather").exists():
            parts.append(pd.read_feather(CB / f"{s}-USD_ext.feather"))
        t = pd.concat(parts).drop_duplicates("time").sort_values("time")
        t = t.rename(columns={"time": "date"})[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
        t["date"] = pd.to_datetime(t["date"], utc=True)
        p = OUT / f"{s}_USDT-15m.feather"
        t.to_feather(p)
        man[s] = {"bars": int(len(t)), "first": str(t.date.min()), "last": str(t.date.max()),
                  "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        print(s, man[s]["bars"], man[s]["first"][:10], man[s]["last"][:10])
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
