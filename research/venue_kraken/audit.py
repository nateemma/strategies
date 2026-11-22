"""073 A2 (preregistration_phaseA.json): descriptive data audit, Kraken vs binance.us, 2023-01-01..2026-09-07.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.audit
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data"
PAIRS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")
SPAN = (pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2026-09-07", tz="UTC"))


def stats(d: pd.DataFrame, filled: np.ndarray | None) -> dict:
    jump = (d.open.shift(-1) / d.close - 1).abs().dropna()
    return {"bars": int(len(d)),
            "missing_or_filled_share": round(float(filled.mean()), 4) if filled is not None else None,
            "zero_volume_share": round(float((d.volume <= 0).mean()), 4),
            "flat_bar_share": round(float((d.high == d.low).mean()), 4),
            "close_to_next_open_jump_bp_median": round(float(jump.median() * 1e4), 2),
            "close_to_next_open_jump_bp_p99": round(float(jump.quantile(0.99) * 1e4), 1),
            "median_daily_quote_volume_usd": round(float((d.volume * d.close).groupby(d.date.dt.date).sum().median()))}


def main() -> int:
    man = json.loads((DATA / "kraken_priced" / "manifest.json").read_text())
    out = {}
    for s in PAIRS:
        r = {}
        for v, sub in (("kraken", "kraken_priced"), ("binanceus", "binanceus")):
            d = pd.read_feather(DATA / sub / f"{s}_USDT-15m.feather")
            d["date"] = pd.to_datetime(d.date, utc=True)
            d = d[(d.date >= SPAN[0]) & (d.date < SPAN[1])].reset_index(drop=True)
            full = pd.date_range(SPAN[0], SPAN[1], freq="15min", inclusive="left", tz="UTC")
            filled = ~full.isin(d.date) if v == "binanceus" else None
            if v == "kraken":       # convert.py filled no-trade intervals as zero-volume flat bars
                filled = ((d.volume <= 0) & (d.high == d.low)).to_numpy()
            r[v] = stats(d, np.asarray(filled))
        k = pd.read_feather(DATA / "kraken_priced" / f"{s}_USDT-15m.feather")
        b = pd.read_feather(DATA / "binanceus" / f"{s}_USDT-15m.feather")
        for d in (k, b):
            d["date"] = pd.to_datetime(d.date, utc=True)
        m = k.merge(b, on="date", suffixes=("_k", "_b"))
        m = m[(m.date >= SPAN[0]) & (m.date < SPAN[1])]
        dev = np.log(m.close_k / m.close_b).abs()
        live = (m.volume_k > 0) & (m.volume_b > 0)
        r["close_deviation_bp"] = {"median": round(float(dev.median() * 1e4), 1), "p99": round(float(dev.quantile(.99) * 1e4), 1),
                                   "p99_both_traded": round(float(dev[live].quantile(.99) * 1e4), 1),
                                   "p99_binanceus_zero_volume": round(float(dev[m.volume_b <= 0].quantile(.99) * 1e4), 1)
                                   if (m.volume_b <= 0).any() else None}
        r["kraken_manifest"] = man[s]
        out[s] = r
        print(f"{s:5} zero-vol K {r['kraken']['zero_volume_share']:.3f} B {r['binanceus']['zero_volume_share']:.3f} | "
              f"jump p99 bp K {r['kraken']['close_to_next_open_jump_bp_p99']} B {r['binanceus']['close_to_next_open_jump_bp_p99']} | "
              f"$/day K {r['kraken']['median_daily_quote_volume_usd']:,} B {r['binanceus']['median_daily_quote_volume_usd']:,} | "
              f"dev p99 {r['close_deviation_bp']['p99']} (B zero-vol {r['close_deviation_bp']['p99_binanceus_zero_volume']})")
    (HERE / "audit.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
