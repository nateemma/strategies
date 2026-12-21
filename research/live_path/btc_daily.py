"""091: refresh the BTC/USD daily closes the live bear regime reads (Kraken public OHLC, interval 1 day, up to 720
days). Keeps completed UTC days only (the API's last row is the day in progress). Public endpoint, no key.
  python -m research.live_path.btc_daily            -> user_data/data/kraken_live/BTC_USD-1d.feather + stamp
"""
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2].parent / "data" / "kraken_live"
URL = "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1440"


def fetch() -> pd.DataFrame:
    req = urllib.request.Request(URL, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=30) as r:
        doc = json.load(r)
    if doc.get("error"):
        raise RuntimeError(f"Kraken OHLC error: {doc['error']}")
    rows = next(v for k, v in doc["result"].items() if k != "last")
    d = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"])
    d["date"] = pd.to_datetime(d["time"].astype(int), unit="s", utc=True)
    d = d[["date", "open", "high", "low", "close", "volume"]].astype(
        {c: float for c in ("open", "high", "low", "close", "volume")})
    today = pd.Timestamp(datetime.now(timezone.utc).date(), tz="UTC")
    return d[d["date"] < today].reset_index(drop=True)     # completed days only


def main() -> int:
    d = fetch()
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_feather(OUT / "BTC_USD-1d.feather")
    stamp = {"fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rows": len(d),
             "first": str(d["date"].min().date()), "last": str(d["date"].max().date()), "source": URL}
    (OUT / "BTC_USD-1d.json").write_text(json.dumps(stamp, indent=1) + "\n")
    print(stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
