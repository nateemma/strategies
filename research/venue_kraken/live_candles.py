"""Live-candle agreement: Kraken's public OHLC endpoint (what freqtrade's live/dry mode reads, last 720 x 15m) vs the
forward bars we build from public trades (research/venue_kraken/forward.py fwd15) on their overlap. No keys.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.live_candles

Per pair, on completed bars inside both series: OHLC equal within 1e-6 relative, volume within 1%; endpoint bars with
volume 0 (no trades) are counted apart (trade-built bars have no row for an empty interval). -> live_candles.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
from research.venue_kraken.forward import EXT, SYMS  # noqa: E402


def main() -> int:
    import ccxt

    ex = ccxt.kraken({"enableRateLimit": True, "timeout": 30000})
    doc = {"checked_at": pd.Timestamp.now(tz="UTC").isoformat(), "pairs": {}}
    for s in SYMS:
        o = ex.fetch_ohlcv(f"{s}/USD", "15m", limit=720)
        live = pd.DataFrame(o, columns=["ts", "open", "high", "low", "close", "volume"])
        live["date"] = pd.to_datetime(live.ts, unit="ms", utc=True)
        live = live.iloc[:-1]                                   # last bar still forming
        fwd = pd.read_feather(EXT / "fwd15" / f"{s}USD_15.feather")
        fwd = fwd[fwd.date < fwd.date.max()]                    # our last bar may be partial
        lo, hi = max(live.date.min(), fwd.date.min()), min(live.date.max(), fwd.date.max())
        L = live[(live.date >= lo) & (live.date <= hi)]
        empty = L.volume == 0
        m = L[~empty].merge(fwd, on="date", how="left", suffixes=("", "_f"))
        ok = m.open_f.notna()
        for c in ("open", "high", "low", "close"):
            ok &= (m[c] - m[f"{c}_f"]).abs() <= 1e-6 * m[c].abs()
        vol_ok = (m.volume - m.volume_f).abs() <= 0.01 * m.volume
        extra = fwd[(fwd.date >= lo) & (fwd.date <= hi) & ~fwd.date.isin(L.date[~empty])]
        r = {"overlap": [str(lo), str(hi)], "live_bars": int(len(L)), "live_empty_bars": int(empty.sum()),
             "compared": int(len(m)), "missing_in_fwd": int(m.open_f.isna().sum()),
             "ohlc_match": round(float(ok.mean()), 4), "ohlc_and_volume_match": round(float((ok & vol_ok).mean()), 4),
             "fwd_bars_not_in_live": int(len(extra)),
             "max_close_rel_diff": float(((m.close - m.close_f).abs() / m.close).max())}
        r["status"] = "AGREE" if r["ohlc_and_volume_match"] >= 0.99 and r["fwd_bars_not_in_live"] == 0 else "DIFFERS"
        doc["pairs"][s] = r
        print(s, r, flush=True)
    doc["all_agree"] = all(r["status"] == "AGREE" for r in doc["pairs"].values())
    (HERE / "live_candles.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("all agree:", doc["all_agree"])
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1])]
    raise SystemExit(main())
