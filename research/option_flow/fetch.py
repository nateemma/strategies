"""076: download every Deribit BTC option trade in the free history window (rolling ~2 years; starts 2024-11-21 as of
2026-12-03) to data/external/deribit_options/BTC/<day>.parquet, oldest day first, resumable (finished days skipped).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.option_flow.fetch [--start 2024-11-20] [--end 2026-09-08]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

import pandas as pd

from research.nonprice_gate.common import EXTERNAL

OUT = EXTERNAL / "deribit_options" / "BTC"
URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
COLS = ["trade_id", "timestamp", "instrument_name", "direction", "amount", "price", "iv", "index_price", "mark_price"]


def _get(start: int, end: int) -> dict:
    q = f"{URL}?currency=BTC&kind=option&start_timestamp={start}&end_timestamp={end}&count=1000&sorting=asc"
    for k in range(6):
        try:
            req = urllib.request.Request(q, headers={"User-Agent": "research-client"})
            return json.loads(urllib.request.urlopen(req, timeout=60).read())["result"]
        except Exception as e:                                  # network / 429: back off and retry
            print("   retry", k, e, flush=True)
            time.sleep(5 * 2 ** k)
    raise SystemExit(f"failed {start}..{end}")


def day(d: pd.Timestamp) -> pd.DataFrame:
    s0, end = int(d.timestamp() * 1000), int((d + pd.Timedelta(days=1)).timestamp() * 1000) - 1
    rows, seen, s = [], set(), s0
    while True:
        r = _get(s, end)
        new = [t for t in r["trades"] if t["trade_id"] not in seen]
        rows += new
        seen.update(t["trade_id"] for t in new)
        if not r.get("has_more") or not r["trades"]:
            break
        last = r["trades"][-1]["timestamp"]
        s = last if new else last + 1
        time.sleep(0.1)
    df = pd.DataFrame(rows, columns=COLS) if rows else pd.DataFrame(columns=COLS)
    return df.sort_values(["timestamp", "trade_id"]).reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-11-21")
    ap.add_argument("--end", default="2026-09-08")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for d in pd.date_range(a.start, a.end, freq="D", tz="UTC", inclusive="left"):
        p = OUT / f"{d:%Y-%m-%d}.parquet"
        if p.exists():
            continue
        t0 = time.time()
        df = day(d)
        if not len(df):
            print(f"{d:%Y-%m-%d} EMPTY -- outside the free window? stopping", flush=True)
            return 1
        df.to_parquet(p.with_suffix(".tmp"), index=False)
        p.with_suffix(".tmp").rename(p)
        print(f"{d:%Y-%m-%d} {len(df)} trades {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
