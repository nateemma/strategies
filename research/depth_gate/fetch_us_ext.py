"""053 part 3b amendment 2: extend 035's binance.us 15m klines (with trade counts) from 2026-09-01 to now.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.fetch_us_ext

Only the module's own https constant (new_inputs.fetch.US) is fetched; responses are parsed with json only and
stored as fetched (one JSON list per page) in data/external/us_spot_ext/<SYM>/klines.jsonl. Re-running replaces
the files. 035's files are not touched.
"""
from __future__ import annotations

import json
import sys
import time

from research.depth_gate import common as C
from research.new_inputs import fetch as F035

START_MS = 1788220800000          # 2026-09-01 00:00 UTC
ROOT = C.EXTERNAL / "us_spot_ext"


def main() -> int:
    end = int(time.time() // 900 * 900 * 1000)
    for sym in [s for s in C.SYMS if s != "BTCUSDT"]:
        dest = ROOT / sym / "klines.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        start, pages, lines = START_MS, 0, []
        while start < end:
            st, body = F035._get(f"{F035.US}?symbol={sym}&interval=15m&limit=1000&startTime={start}")
            if st != 200:
                raise RuntimeError(f"{sym}: HTTP {st} at {start}")
            rows = json.loads(body)
            if not isinstance(rows, list) or not rows:
                break
            rows = [r for r in rows if isinstance(r, list) and len(r) >= 9 and r[0] < end]
            if not rows:
                break
            lines.append(json.dumps(rows))
            pages += 1
            start = rows[-1][0] + 900_000
            time.sleep(0.25)
        dest.write_text("\n".join(lines) + "\n")
        print(sym, "pages", pages, "rows", sum(len(json.loads(x)) for x in lines), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
