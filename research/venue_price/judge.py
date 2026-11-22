"""071 venue-price reading (preregistration.json): the width book on Coinbase candles vs the recorded binance.us book,
with Kraken costs applied offline per trade.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_price.judge
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARM, CONTROL = "cbp_w_free_b150w", "w_free_b150w"
FEES = {"binanceus_0.10": 0.0010, "kraken_tier_0.26": 0.0026, "kraken_base_0.40": 0.0040}
SPREAD = {"binanceus_0.10": 0.0, "kraken_tier_0.26": 0.0002, "kraken_base_0.40": 0.0002}   # half-spread, deep book
YEARS = {"early": 8 * 90 / 365.25, "late": 7 * 90 / 365.25}


def net_at(t: pd.DataFrame, k: str) -> pd.Series:
    """profit_abs already includes 0.10% per side (the backtest fee); add the venue's extra fee and half-spread"""
    st = t.stake_amount.astype(float)
    return t.profit_abs.astype(float) - st * 2 * (FEES[k] - 0.0010) - st * 2 * SPREAD[k]


def overlap(a: pd.DataFrame, c: pd.DataFrame) -> float:
    """share of control trades with a same-pair arm trade opened within +-1 bar"""
    if not len(c):
        return float("nan")
    ao = {p: pd.DatetimeIndex(pd.to_datetime(g.open_date, utc=True)).sort_values() for p, g in a.groupby("pair")}
    hit = 0
    for p, d in zip(c.pair, pd.to_datetime(c.open_date, utc=True)):
        x = ao.get(p)
        if x is not None and len(x) and np.min(np.abs((x - d).total_seconds())) <= 15 * 60:
            hit += 1
    return hit / len(c)


def read(arm: pd.DataFrame, ctl: pd.DataFrame) -> dict:
    out = {}
    for era in ("early", "late"):
        a, c = arm[arm.era == era], ctl[ctl.era == era]
        r = {"trades": {"arm": int(len(a)), "control": int(len(c))},
             "control_net5": round(float(c.net5.sum()), 2), "control_net_0.10": round(float(net_at(c, "binanceus_0.10").sum()), 2),
             "arm_gross_per_trade_bp": round(float((a.profit_ratio.astype(float) + 2 * 0.0010).mean() * 1e4), 2) if len(a) else None,
             "control_gross_per_trade_bp": round(float((c.profit_ratio.astype(float) + 2 * 0.0010).mean() * 1e4), 2) if len(c) else None,
             "stake_vs_control": round(float(a.stake_amount.astype(float).mean() / c.stake_amount.astype(float).mean()), 4)
             if len(a) and len(c) else None,
             "entry_overlap_share": round(overlap(a, c), 4)}
        for k in FEES:
            v = float(net_at(a, k).sum())
            r[f"arm_net_{k}"] = round(v, 2)
            r[f"arm_pct_per_year_{k}"] = round(100 * v / 2500 / YEARS[era], 2)
        r["per_pair_arm_net_0.10"] = {p: round(float(net_at(g, "binanceus_0.10").sum()), 2) for p, g in a.groupby("pair")}
        r["per_pair_control_net_0.10"] = {p: round(float(net_at(g, "binanceus_0.10").sum()), 2) for p, g in c.groupby("pair")}
        out[era] = r
    pos = {k: all(out[e][f"arm_net_{k}"] > 0 for e in out) for k in FEES}
    if pos["kraken_base_0.40"]:
        reading = "EDGE_TRANSFERS"
    elif pos["kraken_tier_0.26"]:
        reading = "EDGE_TRANSFERS_AT_TIER"
    elif all(out[e]["arm_net_binanceus_0.10"] <= 0 for e in out):
        reading = "BINANCE_US_SPECIFIC"
    else:
        reading = "MIXED"
    return {"reading": reading, "halves": out}


def main() -> int:
    from research.wfilter.judge import trades

    doc = read(trades(ARM), trades(CONTROL))
    (HERE / "verdict.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(doc["reading"], json.dumps({e: {k: v for k, v in r.items() if k.startswith("arm_pct")} for e, r in doc["halves"].items()}))
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "evaluation")]
    sys.exit(main())
