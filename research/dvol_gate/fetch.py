"""075: download Deribit BTC DVOL (hourly OHLC) to data/external/deribit_dvol/, sha256 in manifest_075.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.dvol_gate.fetch
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request

import pandas as pd

from research.dvol_gate import common as C

URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
START_MS = 1616544000000                       # 2021-03-24, the index's first value


def fetch(currency: str) -> pd.DataFrame:
    rows, end = [], int(time.time() * 1000)
    while end > START_MS:
        q = f"{URL}?currency={currency}&start_timestamp={START_MS}&end_timestamp={end}&resolution=3600"
        req = urllib.request.Request(q, headers={"User-Agent": "research-client"})
        r = json.loads(urllib.request.urlopen(req, timeout=30).read())["result"]
        rows += r["data"]
        if not r.get("continuation") or not r["data"]:
            break
        end = int(r["continuation"])
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"]).drop_duplicates("ts").sort_values("ts")
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.reset_index(drop=True)


def main() -> int:
    C.DVOL_DIR.mkdir(parents=True, exist_ok=True)
    man = {}
    for cur in ("BTC",):
        df = fetch(cur)
        p = C.DVOL_DIR / f"{cur}_dvol_1h.csv"
        df.to_csv(p, index=False)
        man[str(p)] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "rows": len(df),
                       "first": str(df["ts"].iloc[0]), "last": str(df["ts"].iloc[-1]),
                       "fetched": pd.Timestamp.now(tz="UTC").isoformat()}
        print(cur, man[str(p)])
    C.MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
