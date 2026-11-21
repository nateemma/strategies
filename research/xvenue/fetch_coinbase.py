"""064: download Coinbase Exchange public 15m candles (preregistration_coinbase.json). Resumable.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xvenue.fetch_coinbase

Public endpoint, no key. Each 300-bar window is cached as one JSON line in data/external/coinbase/<PID>.jsonl
(rerunning skips cached windows); the finished table is <PID>.feather (time = bar open UTC, open, high, low,
close, volume) and manifest_coinbase.json records per-product coverage and sha256.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

from research.xvenue.screen import DATA, END, PAIRS

DIR = DATA / "external" / "coinbase"
PRODUCTS = (*[f"{s}-USD" for s in PAIRS], "USDT-USD")
START = pd.Timestamp("2021-01-01", tz="UTC")
STEP = pd.Timedelta(minutes=15 * 300)
PAUSE = 0.34                                       # <= 3 requests / s
URL = "https://api.exchange.coinbase.com/products/{pid}/candles?granularity=900&start={a}&end={b}"


def _get(url: str, tries: int = 6):
    req = urllib.request.Request(url, headers={"User-Agent": "freqtrade-research/064"})  # noqa: S310
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 ** i)
    raise RuntimeError(f"failed after {tries} tries: {url}")


def fetch(pid: str, start=START, end=END, suffix: str = "") -> pd.DataFrame:
    cache = DIR / f"{pid}{suffix}.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[r["a"]] = r["rows"]
    a = start
    with cache.open("a") as fh:
        while a <= end:
            b = min(a + STEP - pd.Timedelta(minutes=15), end)   # inclusive end: 300 bars
            key = a.isoformat()
            if key not in done:
                rows = _get(URL.format(pid=pid, a=a.strftime("%Y-%m-%dT%H:%M:%SZ"), b=b.strftime("%Y-%m-%dT%H:%M:%SZ")))
                fh.write(json.dumps({"a": key, "rows": rows}) + "\n")
                fh.flush()
                done[key] = rows
                time.sleep(PAUSE)
            a = a + STEP
    rows = [r for v in done.values() for r in v]
    t = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    t["time"] = pd.to_datetime(t.time, unit="s", utc=True)
    t = t.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    return t[(t.time >= start) & (t.time <= end)][["time", "open", "high", "low", "close", "volume"]]


def main(argv=None) -> int:
    """--ext: the 066 top-up, END + 15 min .. the last closed bar now, written as <PID>_ext.feather"""
    ext = "--ext" in (argv if argv is not None else sys.argv[1:])
    start, end, suffix = START, END, ""
    if ext:
        start = END + pd.Timedelta(minutes=15)
        end = pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(minutes=15)
        suffix = "_ext"
    DIR.mkdir(parents=True, exist_ok=True)
    man = {}
    for pid in PRODUCTS:
        t0 = time.time()
        t = fetch(pid, start, end, suffix)
        p = DIR / f"{pid}{suffix}.feather"
        t.reset_index(drop=True).to_feather(p)
        man[pid] = {"bars": int(len(t)), "first": str(t.time.min()) if len(t) else None,
                    "last": str(t.time.max()) if len(t) else None,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        print(f"   {pid}: {len(t)} bars {man[pid]['first']} .. {man[pid]['last']} ({time.time() - t0:.0f} s)", flush=True)
    (DATA / "external" / f"manifest_coinbase{suffix}.json").write_text(json.dumps(man, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
