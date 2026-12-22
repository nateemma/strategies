"""Standalone binance.us depth recorder for candidate pairs (070 pair screen; user 2026-11-22: "set up the depth
recorder"). Read-only public order books, no keys, no trading, no contact with any bot.

Every 15 min, about 5 s after the boundary T, it fetches the 20-level book of each pair in depth_recorder_pairs.json
and appends one record per pair to <ROOT>/depth-YYYY-MM-DD.jsonl.gz, in exactly the 036 live recorder's format
(utils/ExecutionRecorder._DailyWriter; key "schedule|<pair>|<T>", trigger "schedule"), so research/live_pnl's cost tools
read it unchanged. SOL and XRP are also recorded by live1, as a parity check. Failures are recorded as
depth_missing with the error and never stop the loop.

    scripts/depth_recorder.sh start | stop | status        (ROOT = user_data/data/depth_recorder/universe1)

073 (Kraken): `--venue kraken` records Kraken's public books for depth_recorder_pairs_kraken.json (USD quotes) to
user_data/data/depth_recorder/kraken1, same format; `scripts/depth_recorder.sh start kraken`. Default venue unchanged.
`--venue kraken_book` (B10): the Kraken book's 10 traded pairs -> kraken2; `scripts/depth_recorder.sh start kraken_book`.
"""
from __future__ import annotations

import json
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
VENUES = {   # venue -> (ccxt exchange id, run id / data dir name, pairs file)
    "binanceus": ("binanceus", "universe1", HERE / "depth_recorder_pairs.json"),
    "kraken": ("kraken", "kraken1", HERE / "depth_recorder_pairs_kraken.json"),
    # backlog B10 (owner OK 2026-12-21): the Kraken book's 10 traded pairs, for an order-book information study
    "kraken_book": ("kraken", "kraken2", HERE / "depth_recorder_pairs_kraken_book.json"),
}
EXCHANGE, RUN_ID, PAIRS = VENUES["binanceus"]
ROOT = STRAT.parents[1] / "user_data" / "data" / "depth_recorder" / RUN_ID
LEVELS = 20
OFFSET_S = 5
_stop = False


def _halt(*_):
    global _stop
    _stop = True


def snapshot(ex, pair: str, t: datetime) -> dict:
    rec = {"run_id": RUN_ID, "pair": pair, "time": t.isoformat(), "trigger": "schedule"}
    try:
        ob = ex.fetch_order_book(pair, limit=LEVELS)
        bids = [[float(p), float(q)] for p, q, *_ in ob["bids"][:LEVELS]]
        asks = [[float(p), float(q)] for p, q, *_ in ob["asks"][:LEVELS]]
        mid = (bids[0][0] + asks[0][0]) / 2 if bids and asks else None
        rec |= {"bids": bids, "asks": asks, "mid": mid, "depth_missing": not (bids and asks)}
    except Exception as e:                       # noqa: BLE001 -- recorded, never fatal
        rec |= {"bids": [], "asks": [], "mid": None, "depth_missing": True, "error": f"{type(e).__name__}: {e}"[:300]}
    rec["fetched_at"] = datetime.now(timezone.utc).isoformat()
    return rec


def main(argv=()) -> int:
    import ccxt

    global EXCHANGE, RUN_ID, PAIRS, ROOT
    if "--venue" in argv:
        EXCHANGE, RUN_ID, PAIRS = VENUES[argv[list(argv).index("--venue") + 1]]
        ROOT = ROOT.parent / RUN_ID

    sys.path.insert(0, str(STRAT))
    from utils.ExecutionRecorder import _DailyWriter

    signal.signal(signal.SIGTERM, _halt)
    signal.signal(signal.SIGINT, _halt)
    pairs = json.loads(PAIRS.read_text())
    ex = getattr(ccxt, EXCHANGE)({"enableRateLimit": True, "timeout": 10000})
    w = _DailyWriter(ROOT)
    print(f"depth recorder {RUN_ID}: {len(pairs)} pairs -> {ROOT}", flush=True)
    while not _stop:
        now = datetime.now(timezone.utc)
        t = datetime.fromtimestamp(int(now.timestamp()) // 900 * 900, tz=timezone.utc)
        nxt = t + timedelta(minutes=15)
        if (now - t).total_seconds() > OFFSET_S + 120:          # too late for this boundary: wait for the next
            while not _stop and datetime.now(timezone.utc) < nxt + timedelta(seconds=OFFSET_S):
                time.sleep(1)
            continue
        while not _stop and datetime.now(timezone.utc) < t + timedelta(seconds=OFFSET_S):
            time.sleep(0.5)
        if _stop:
            break
        day, ok = t.strftime("%Y-%m-%d"), 0
        for p in pairs:
            if _stop:
                break
            key = f"schedule|{p}|{t.isoformat()}"
            if w.has("depth", day, key):
                continue
            r = snapshot(ex, p, t)
            w.write("depth", day, key, r)
            ok += not r["depth_missing"]
        print(f"{t.isoformat()} {ok}/{len(pairs)} ok ({(datetime.now(timezone.utc) - t).total_seconds():.0f}s)", flush=True)
        while not _stop and datetime.now(timezone.utc) < nxt + timedelta(seconds=OFFSET_S):
            time.sleep(1)
    print("depth recorder stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
