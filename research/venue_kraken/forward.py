"""073 A3 (preregistration_phaseA.json): extend Kraken 15m candles past the archive (2026-09-30) from Kraken's PUBLIC
trade history (no keys), aggregated to 15m OHLCV, resumable per pair; and the acceptance check on the archive overlap.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.forward fetch [SYM ...]
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.forward check

Trades -> user_data/data/external/kraken/trades/<SYM>USD.parquet (checkpointed); bars -> .../fwd15/<SYM>USD_15.feather.
Accepted iff on 2026-09-01..09-30 >= 99% of archive bars are reproduced (|OHLC| rel diff <= 1e-6, volume within 1%).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXT = HERE.parents[2] / "data" / "external" / "kraken"
START = pd.Timestamp("2026-09-01", tz="UTC")
SYMS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT", "BTC", "ETH")
OVERLAP = (pd.Timestamp("2026-09-01", tz="UTC"), pd.Timestamp("2026-10-01", tz="UTC"))


def fetch(sym: str) -> None:
    import ccxt

    # Raw /0/public/Trades paged by its own `last` cursor (ns), as Kraken documents. ccxt's fetch_trades sends `since`
    # in whole seconds, so a burst of >1000 trades inside one second can never be paged past (SOL stalled 2026-09-07).
    ex = ccxt.kraken({"enableRateLimit": True, "timeout": 30000})
    ex.load_markets()
    pair = ex.market(f"{sym}/USD")["id"]
    p = EXT / "trades" / f"{sym}USD.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    have = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["id", "ts", "price", "amount"])
    since_ns = (int(have.ts.max()) if len(have) else int(START.timestamp() * 1000)) * 1_000_000
    now_ns = (int(time.time() * 1000) - 15 * 60 * 1000) * 1_000_000
    buf, calls, empties = [], 0, 0
    while since_ns < now_ns:
        try:
            res = ex.publicGetTrades({"pair": pair, "since": str(since_ns), "count": 1000})["result"]
        except Exception as e:                          # noqa: BLE001 -- transient network / rate limit
            print(sym, "retry", type(e).__name__, str(e)[:120], flush=True)
            time.sleep(10)
            continue
        calls += 1
        tr = next((v for k, v in res.items() if k != "last"), [])
        if not tr:                                       # nothing after the cursor yet: retry a few times, then stop
            empties += 1
            if empties >= 10:
                print(sym, "stopping: 10 empty pages at", pd.Timestamp(since_ns, unit="ns", tz="UTC"), flush=True)
                break
            time.sleep(10)
            continue
        empties = 0
        # row: [price, volume, time (s), side, type, misc, trade_id]; ts truncated to ms exactly as ccxt did
        buf += [(str(t[6]), int(float(t[2]) * 1000), float(t[0]), float(t[1])) for t in tr]
        nxt = int(res["last"])
        since_ns = nxt if nxt > since_ns else since_ns + 1
        if calls % 200 == 0 or since_ns >= now_ns:
            have = pd.concat([have, pd.DataFrame(buf, columns=have.columns)]).drop_duplicates(["id", "ts", "price", "amount"])
            have.to_parquet(p, index=False)
            buf = []
            print(sym, pd.Timestamp(since_ns, unit="ns", tz="UTC"), len(have), "trades", calls, "calls", flush=True)
    if buf:
        have = pd.concat([have, pd.DataFrame(buf, columns=have.columns)]).drop_duplicates(["id", "ts", "price", "amount"])
        have.to_parquet(p, index=False)
    bars(sym)


def bars(sym: str) -> pd.DataFrame:
    t = pd.read_parquet(EXT / "trades" / f"{sym}USD.parquet").sort_values(["ts", "id"])
    t["date"] = pd.to_datetime(t.ts, unit="ms", utc=True).dt.floor("15min")
    g = t.groupby("date")
    b = pd.DataFrame({"open": g.price.first(), "high": g.price.max(), "low": g.price.min(), "close": g.price.last(),
                      "volume": g.amount.sum()}).reset_index()
    out = EXT / "fwd15" / f"{sym}USD_15.feather"
    out.parent.mkdir(parents=True, exist_ok=True)
    b.to_feather(out)
    return b


def check() -> int:
    from research.venue_kraken.convert import KRAKEN_NAME

    doc = {}
    for s in SYMS:
        f = EXT / "fwd15" / f"{s}USD_15.feather"
        if not f.exists():
            doc[s] = {"status": "MISSING"}
            continue
        a = pd.read_csv(EXT / "ohlcvt15" / f"{KRAKEN_NAME.get(s, s)}USD_15.csv", header=None,
                        names=["ts", "open", "high", "low", "close", "volume", "trades"])
        a["date"] = pd.to_datetime(a.ts, unit="s", utc=True)
        a = a[(a.date >= OVERLAP[0]) & (a.date < OVERLAP[1])]
        m = a.merge(pd.read_feather(f), on="date", how="left", suffixes=("", "_f"))
        ok = m.close_f.notna()
        for c in ("open", "high", "low", "close"):
            ok &= ((m[c] - m[f"{c}_f"]).abs() <= 1e-6 * m[c].abs())
        ok &= (m.volume - m.volume_f).abs() <= 0.01 * m.volume
        share = float(ok.mean()) if len(m) else 0.0
        doc[s] = {"archive_bars": int(len(m)), "reproduced_share": round(share, 4), "status": "ACCEPTED" if share >= 0.99 else "REJECTED"}
        print(s, doc[s])
    (HERE / "forward_check.json").write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1])]
    if sys.argv[1] == "fetch":
        for s in (sys.argv[2:] or SYMS):
            fetch(s)
    else:
        sys.exit(check())
