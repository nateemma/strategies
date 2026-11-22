"""073 A1 (preregistration_phaseA.json): read each Kraken book at the Kraken Pro fee tier its own traded volume reaches.

Tier for a trade = the tier of the book's traded notional (sum of 2 x stake, by trade open month) over the PREVIOUS
calendar month; the first month uses its own month. taker: entry + exit taker; maker: entry maker, exit taker (maker-if-
filled, an upper bound). net = profit_abs - stake x (f_entry + f_exit - 2 x 0.10%) - stake x 2 x 2 bp.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.tiers [book ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FEES = json.loads((HERE / "fees_20261122.json").read_text())["tiers"]
BT_FEE, SPREAD = 0.0010, 0.0002
YEARS = {"early": 8 * 90 / 365.25, "late": 7 * 90 / 365.25}
BOOKS = {"w_free_b150w": 2500, "cs_aro": 10000, "cs_aro_all3k": 10000, "cs_aro_50k": 50000, "cs_aro_all3k_50k": 50000}


def tier(notional: float) -> dict:
    """the schedule row for a 30-day volume (fees in percent -> fractions)"""
    row = max((t for t in FEES if notional >= t["min_usd"]), key=lambda t: t["min_usd"])
    return {"min_usd": row["min_usd"], "maker": row["maker"] / 100, "taker": row["taker"] / 100}


def with_tiers(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["stake"] = t.stake_amount.astype(float)
    t["month"] = pd.to_datetime(t.open_date, utc=True).dt.tz_localize(None).dt.to_period("M")
    vol = (2 * t.stake).groupby(t.month).sum()
    months = pd.period_range(vol.index.min(), vol.index.max(), freq="M")
    vol = vol.reindex(months, fill_value=0.0)
    prev = vol.shift(1)
    prev.iloc[0] = vol.iloc[0]
    tiers = {m: tier(v) for m, v in prev.items()}
    t["tier_min_usd"] = t.month.map(lambda m: tiers[m]["min_usd"])
    for k in ("maker", "taker"):
        t[f"f_{k}"] = t.month.map(lambda m, k=k: tiers[m][k])
    pa = t.profit_abs.astype(float)
    t["net_taker"] = pa - t.stake * (2 * t.f_taker - 2 * BT_FEE) - t.stake * 2 * SPREAD
    t["net_maker"] = pa - t.stake * (t.f_maker + t.f_taker - 2 * BT_FEE) - t.stake * 2 * SPREAD
    return t


def read_book(t: pd.DataFrame, wallet: float) -> dict:
    t = with_tiers(t)
    out = {}
    for era, g in t.groupby("era"):
        r = {"trades": int(len(g)), "tier_share": {str(k): round(float(v), 3) for k, v in
                                                   g.tier_min_usd.value_counts(normalize=True).sort_index().items()}}
        for k in ("taker", "maker"):
            r[f"pct_per_year_{k}"] = round(100 * float(g[f"net_{k}"].sum()) / wallet / YEARS[era], 2)
        out[era] = r
    bar = lambda k: all(out[e][f"pct_per_year_{k}"] > 10 for e in out)
    edge = lambda k: all(out[e][f"pct_per_year_{k}"] > 0 for e in out)
    out["reading"] = {k: ("WORTHWHILE" if bar(k) else "EDGE" if edge(k) else "NO") for k in ("taker", "maker")}
    return out


def main(argv) -> int:
    from research.wfilter.judge import trades

    out = {}
    for b, w in BOOKS.items():
        if argv and b not in argv:
            continue
        try:
            out[b] = d = read_book(trades(f"krk_{b}"), w)
        except FileNotFoundError as e:
            print(b, "missing:", e.filename)
            continue
        print(b, d["reading"], {e: {k: v for k, v in d[e].items() if k.startswith("pct")} for e in ("early", "late")})
        print("   tiers", {e: d[e]["tier_share"] for e in ("early", "late")})
    p = HERE / "verdict_tiers.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps(prev | out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "evaluation")]
    sys.exit(main(sys.argv[1:]))
