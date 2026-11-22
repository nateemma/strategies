"""Descriptive: binance.us round-trip cost vs stake per pair, from the 036 live1 depth recordings (20 levels per side,
every 15 min, 2026-10-16 on). No P&L is read or restated (that waits for the 036 gate).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.live_pnl.stake_cost

Round trip at stake S = buy walk + sell walk at S (bps vs mid) + 2 x 10 bp binance.us fee. When S exceeds the 20 recorded
levels the rest is priced at the last level (research/live_pnl/depth.walk_cost_bps), so that cost is a LOWER bound; the
share of such snapshots is reported. Kraken comparison: 2 x 40 bp base taker (+ 2 x 26 bp tier) plus an assumed 2 bp
half-spread each side, no impact (Kraken depth not recorded). Writes research/live_pnl/stake_cost.json.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.live_pnl.depth import walk_cost_bps

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
REC = STRAT.parents[1] / "user_data" / "data" / "live_nnnc" / "live1"
STAKES = (150, 300, 500, 1000, 3000, 5000, 10000)
FEE_BUS = 10.0
KRAKEN = {"kraken_base": 2 * 40.0 + 2 * 2.0, "kraken_tier": 2 * 26.0 + 2 * 2.0}


def rows():
    for f in sorted(REC.glob("depth-*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("trigger") != "schedule" or r.get("depth_missing") or not r.get("bids") or not r.get("asks"):
                    continue
                mid = float(r["mid"])
                out = {"pair": r["pair"].split("/")[0], "T": r["time"],
                       "book_bid_usd": sum(p * q for p, q in r["bids"]), "book_ask_usd": sum(p * q for p, q in r["asks"])}
                for s in STAKES:
                    b, xb = walk_cost_bps(r["asks"], mid, s, "buy")
                    a, xa = walk_cost_bps(r["bids"], mid, s, "sell")
                    out[f"rt_{s}"] = b + a + 2 * FEE_BUS
                    out[f"buy_{s}"], out[f"sell_{s}"] = b, a          # one-way walks (entry_cost.py)
                    out[f"x_{s}"] = bool(xb or xa)
                yield out


def main() -> int:
    t = pd.DataFrame(rows()).drop_duplicates(["pair", "T"])
    doc = {"span": [str(t["T"].min()), str(t["T"].max())], "snapshots": int(len(t)), "stakes": list(STAKES),
           "kraken_rt_bp": KRAKEN, "per_pair": {}}
    for p, g in t.groupby("pair"):
        r = {"snapshots": int(len(g)), "median_book_usd_20_levels": {"bid": round(float(g.book_bid_usd.median())),
                                                                     "ask": round(float(g.book_ask_usd.median()))}}
        for s in STAKES:
            v = g[f"rt_{s}"]
            r[str(s)] = {"median_bp": round(float(v.median()), 1), "p90_bp": round(float(v.quantile(0.9)), 1),
                         "beyond_20_levels_share": round(float(g[f"x_{s}"].mean()), 3)}
        for k, kr in KRAKEN.items():
            above = [s for s in STAKES if r[str(s)]["median_bp"] > kr]
            r[f"first_stake_where_{k}_is_cheaper"] = above[0] if above else None
        doc["per_pair"][p] = r
    (HERE / "stake_cost.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(doc["span"], doc["snapshots"], "snapshots")
    hdr = "pair  book$bid " + " ".join(f"{s:>7}" for s in STAKES) + "  >K40 >K26"
    print(hdr)
    for p, r in sorted(doc["per_pair"].items(), key=lambda kv: kv[1]["150"]["median_bp"]):
        cells = " ".join(f"{r[str(s)]['median_bp']:6.0f}{'*' if r[str(s)]['beyond_20_levels_share'] > 0.5 else ' '}"
                         for s in STAKES)
        print(f"{p:5} {r['median_book_usd_20_levels']['bid']:8d} {cells}  {r['first_stake_where_kraken_base_is_cheaper']} "
              f"{r['first_stake_where_kraken_tier_is_cheaper']}")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT)]
    sys.exit(main())
