"""073 T016 (preregistration_phaseA.json A5 c_maker_entry): the offline THROUGH re-check of a maker-entry arm.

freqtrade fills a backtest limit entry on TOUCH (entry candle low <= rate). The pre-registered rule is THROUGH: an entry
counts only if the entry candle traded at least 1 bp below its limit (low <= rate x (1 - 1 bp)); an entry filled by
TOUCH but not THROUGH is removed with its P&L (approximation: its slot is not re-used).
Amendment 1 (preregistration_phaseA_amendment1.json, user 2026-11-23): an entry whose limit is at or above the entry
candle's open is MARKETABLE -- it crosses the book on arrival -- so it is charged the TAKER entry fee and, being a taker
fill, is kept regardless of THROUGH. Only resting entries (limit < open) pay the maker fee and face THROUGH. The fill
price stays freqtrade's limit rate (a taker would fill at about the open, i.e. no worse: conservative).

    through(trades with entry_rate, datadir) -> trades + columns entry_low, entry_open, marketable, fill_through
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.maker <plan tag> [...]   # summary per half
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATADIR = HERE.parents[2] / "data" / "kraken_priced"
THROUGH_BP = 1.0


@lru_cache(maxsize=None)
def _candles(datadir: str, pair: str) -> pd.DataFrame:
    d = pd.read_feather(Path(datadir) / f"{pair.replace('/', '_')}-15m.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.set_index("date")[["open", "low"]]


def through(t: pd.DataFrame, datadir: Path = DATADIR) -> pd.DataFrame:
    t = t.copy()
    od = pd.to_datetime(t.open_date, utc=True)
    rows = [_candles(str(datadir), p).reindex([d]).iloc[0] for p, d in zip(t.pair, od)]
    t["entry_low"] = [float(r.low) for r in rows]
    t["entry_open"] = [float(r.open) for r in rows]
    rate = t.entry_rate.astype(float)               # the FIRST entry order's price (open_rate averages adds)
    t["marketable"] = rate >= t.entry_open
    t["fill_through"] = t.marketable | (t.entry_low <= rate * (1.0 - THROUGH_BP / 10_000.0))
    return t


def arm_trades(tag: str) -> pd.DataFrame:
    """every fold's trades of an arm from its backtest result zip (the pool drops open rates), first entry order price"""
    from research.venue_kraken.guards import ARMS, _result

    rows = []
    for p in sorted(ARMS.glob(f"{tag}_f[0-9][0-9]_F[0-9][0-9].json")):
        fold = p.name[len(tag) + 1:len(tag) + 4]
        for t in _result(json.loads(p.read_text()))[0]:
            first = next(o for o in t["orders"] if o.get("ft_is_entry"))
            rows.append({"fold_id": fold, "pair": t["pair"], "open_date": t["open_date"], "profit_abs": t["profit_abs"],
                         "stake_amount": t["stake_amount"], "entry_rate": first["safe_price"]})
    t = pd.DataFrame(rows)
    t["era"] = ["early" if int(f[1:]) < 8 else "late" for f in t.fold_id]
    return t


def summary(tag: str, wallet: float = 10000.0) -> dict:
    from research.venue_kraken.tiers import with_tiers, YEARS

    t = through(arm_trades(tag))
    k_all = with_tiers(t[t.fill_through])          # tiers from the whole book's traded notional (A1), then split by half
    out = {}
    for era, g in t.groupby("era"):
        kept = k_all[k_all.era == era]
        net = kept.net_taker.where(kept.marketable, kept.net_maker)
        out[era] = {"trades_touch": int(len(g)), "trades_kept": int(g.fill_through.sum()),
                    "kept_share": round(float(g.fill_through.mean()), 4),
                    "marketable_share": round(float(g.marketable.mean()), 4),
                    "pct_per_year_through": round(100 * float(net.sum()) / wallet / YEARS[era], 2) if len(kept) else None,
                    "pct_per_year_all_maker_disclosure": round(100 * float(kept.net_maker.sum()) / wallet / YEARS[era], 2)
                    if len(kept) else None}
    return out


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "evaluation")]
    for tag in sys.argv[1:]:
        print(tag, json.dumps(summary(tag)))
