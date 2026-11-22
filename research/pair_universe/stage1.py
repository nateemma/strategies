"""070 stage 1 (preregistration.json): point-in-time liquidity eligibility at each w_free_b150w fold start, from the
trailing 90 days of binance.us 15m candles only. CPU-only, candles only, no return statistic.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.pair_universe.stage1

Writes research/pair_universe/stage1.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
DATA = STRAT.parents[1] / "user_data" / "data" / "binanceus"
PAIRS_FILE = HERE / "candidates.json"
CURRENT = ("AAVE", "AVAX", "BCH", "DOT", "LINK", "LTC", "NEAR", "SOL", "XRP", "ZEC")
MIN_HISTORY = pd.Timedelta(days=365)
TRAIL = pd.Timedelta(days=90)
MAX_ZERO = 0.20
MIN_DAILY_QV = 250_000.0
TOP_N = 20                      # amendment 1 (preregistration_amendment1.json)


def stats(sym: str, starts: list[pd.Timestamp]) -> dict:
    f = DATA / f"{sym}_USDT-15m.feather"
    if not f.exists():
        return {s: {"status": "no_data"} for s in map(str, starts)}
    t = pd.read_feather(f, columns=["date", "close", "volume"])
    t["date"] = pd.to_datetime(t["date"], utc=True)
    first = t.date.min()
    out = {}
    for s in starts:
        w = t[(t.date >= s - TRAIL) & (t.date < s)]
        r = {"first_candle": str(first.date())}
        if first > s - MIN_HISTORY or not len(w):          # no liquidity stats: not rankable
            out[str(s)] = r | {"eligible": False, "why": "history < 365 days"}
            continue
        full = pd.date_range(s - TRAIL, s, freq="15min", inclusive="left")
        zero = 1.0 - float((w.set_index("date").volume.reindex(full).fillna(0) > 0).mean())
        qv = (w.close * w.volume).groupby(w.date.dt.floor("D")).sum()
        med = float(qv.reindex(pd.date_range((s - TRAIL).floor("D"), s.floor("D"), freq="D", inclusive="left"),
                                fill_value=0.0).median())
        ok = zero <= MAX_ZERO and med >= MIN_DAILY_QV
        why = [k for k, b in (("zero-volume share", zero > MAX_ZERO), ("daily quote volume", med < MIN_DAILY_QV)) if b]
        out[str(s)] = r | {"eligible": bool(ok), "why": ", ".join(why) or None, "zero_volume_share": round(zero, 4),
                           "median_daily_quote_volume": round(med, 0)}
    return out


def main() -> int:
    from research.wfilter.scores import plan_folds

    folds = plan_folds("w_free_b150w")
    starts = [f["test_start"] for f in folds]
    syms = sorted(p.split("/")[0] for p in json.loads(PAIRS_FILE.read_text()))
    per = {s: stats(s, starts) for s in syms}
    doc = {"rule": {"min_history_days": 365, "trail_days": 90, "max_zero_volume_share": MAX_ZERO,
                    "min_median_daily_quote_volume": MIN_DAILY_QV, "amendment1_top_n": TOP_N}, "candidates": len(syms), "folds": {}}
    for f, s in zip(folds, map(str, starts)):
        # amendment 1: the TOP_N most-traded pairs with >= 365 days of history (absolute floors reported only)
        hist = [k for k in syms if per[k][s].get("median_daily_quote_volume") is not None]
        el = sorted(sorted(hist, key=lambda k: -per[k][s]["median_daily_quote_volume"])[:TOP_N])
        doc["folds"][f["fold_id"]] = {
            "test_start": s, "eligible_n": len(el), "eligible": el, "new_eligible": [k for k in el if k not in CURRENT],
            "current_10": {k: {kk: per[k][s].get(kk) for kk in ("eligible", "why", "zero_volume_share",
                                                                 "median_daily_quote_volume")} for k in CURRENT},
            "no_data": sorted(k for k in syms if per[k][s].get("status") == "no_data")}
        print(f"{f['fold_id']} {s[:10]}: eligible {len(el)} (new {len(doc['folds'][f['fold_id']]['new_eligible'])}), "
              f"current in top {TOP_N}: {sum(k in el for k in CURRENT)}/10 {sorted(k for k in CURRENT if k in el)}", flush=True)
    doc["per_pair"] = per
    (HERE / "stage1.json").write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
    sys.exit(main())
