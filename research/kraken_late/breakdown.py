"""Kraken late-half breakdown (descriptive, 2026-12-16; user: "start the breakdown with the dust split").

Where does the late half's money go? For g03 (15m, all taker) and E2 (1-minute simulation, maker entries), seeds 1+2,
from committed results only (no new backtests), per half:
  totals       gross (before any fee) / Kraken fees + spread / net, %/yr at the 10,000 USD wallet
  groups       per trade: count, gross bp, cost bp, net bp, net USD, net %/yr contribution, by
               exit reason | agree vs disagree (g03's sizing tag) | pair | band width quintile at the signal bar |
               DUST class vs binance.us:
                 shared  binance.us cs_aro (same seed) entered the same pair within one bar
                 dust    binance.us's signal bar was too thin for this order: quote volume < max(1,000, 10 x stake)
                         (the volume check's own rule) -- binance.us would have rejected or capped it
                 other   binance.us had the volume but took no trade (its prices gave no signal)
The groupings are fixed here before the run; nothing is tuned on the result.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.kraken_late.breakdown
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]

from research.kraken_maker import m1, mk  # noqa: E402
from research.venue_kraken.tiers import BT_FEE, YEARS  # noqa: E402

BUS = STRAT.parent / "data" / "binanceus"
KRK = STRAT.parent / "data" / "kraken_priced"
BOOKS = {"g03_s1": 1, "g03_s2": 2, "E2_1m_s1": 1, "E2_1m_s2": 2}
BUS_RUN = {1: ("cs_aro", 1), 2: ("cs_aro_r2", 2)}
WALLET = 10000


def _bars(root: Path, pair: str) -> pd.DataFrame | None:
    f = root / f"{pair.replace('/', '_')}-15m.feather"
    if not f.is_file():
        return None
    d = pd.read_feather(f)
    d["date"] = pd.to_datetime(d["date"], utc=True)
    d = d.set_index("date")
    mid = d.close.rolling(20).mean()
    sd = d.close.rolling(20).std(ddof=0)
    d["bb_width"] = 4 * sd / mid
    d["qv"] = d.volume * d.close
    return d


def _bus_trades(seed: int) -> pd.DataFrame:
    from evaluation.pool import pool

    rid, s = BUS_RUN[seed]
    plan = json.loads((STRAT / "evaluation" / "folds" / f"plan_{rid}.json").read_text())
    if s != 1:
        for f in plan["folds"]:
            f["arm_tag"] = f"{f['arm_tag']}_s{s}"
    t = pd.DataFrame(pool(plan)["trades"])
    t["open_date"] = pd.to_datetime(t.open_date, utc=True)
    return t[["pair", "open_date"]]


def frame(book: str) -> pd.DataFrame:
    t = m1.trades(book) if "_1m" in book else mk.trades(book)
    w = mk.net(book, t)
    w["gross"] = w.profit_abs + w.stake * 2 * BT_FEE          # before any fee (the backtest charged 0.10 % a side)
    w["cost"] = w.gross - w.net
    w["agree"] = np.where(w.enter_tag.str.endswith(":agree"), "agree", "disagree")
    sig = w.open_date.dt.floor("15min") - pd.Timedelta(minutes=15)
    kb = {p: _bars(KRK, p) for p in w.pair.unique()}
    bb = {p: _bars(BUS, p) for p in w.pair.unique()}
    w["bb_width"] = [kb[p].bb_width.get(x, np.nan) for p, x in zip(w.pair, sig)]
    bus_qv = np.array([bb[p].qv.get(x, 0.0) if bb[p] is not None else 0.0 for p, x in zip(w.pair, sig)])
    bt = _bus_trades(BOOKS[book])
    keys = set()
    for p, o in zip(bt.pair, bt.open_date):
        for k in (-15, 0, 15):
            keys.add((p, o + pd.Timedelta(minutes=k)))
    shared = np.array([(p, o.floor("15min")) in keys for p, o in zip(w.pair, w.open_date)])
    need = np.maximum(1000.0, 10.0 * w.stake.to_numpy())
    w["dust"] = np.where(shared, "shared", np.where(bus_qv < need, "dust", "other"))
    return w


def _grp(g: pd.DataFrame, era: str) -> dict:
    st = g.stake.sum()
    return {"n": int(len(g)), "gross_bp": round(1e4 * g.gross.sum() / st, 1) if st else None,
            "cost_bp": round(1e4 * g.cost.sum() / st, 1) if st else None,
            "net_bp": round(1e4 * g.net.sum() / st, 1) if st else None,
            "net_usd": round(float(g.net.sum()), 0),
            "net_pct_yr": round(100 * float(g.net.sum()) / WALLET / YEARS[era], 2)}


def main() -> int:
    out = {}
    for b in BOOKS:
        w = frame(b)
        w["wq"] = pd.qcut(w.bb_width, 5, labels=[f"q{i}" for i in range(1, 6)])
        r = {}
        for era in ("early", "late"):
            e = w[w.era == era]
            y = YEARS[era]
            r[era] = {"totals_pct_yr": {"gross": round(100 * e.gross.sum() / WALLET / y, 2),
                                        "cost": round(100 * e.cost.sum() / WALLET / y, 2),
                                        "net": round(100 * e.net.sum() / WALLET / y, 2)},
                      "all": _grp(e, era)}
            for col in ("exit_reason", "agree", "dust", "wq", "pair"):
                r[era][col] = {str(k): _grp(g, era) for k, g in e.groupby(col, observed=True)}
        r["width_quintile_edges"] = [round(float(x), 4) for x in w.bb_width.quantile([0, .2, .4, .6, .8, 1])]
        out[b] = r
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "breakdown.json").write_text(json.dumps(out, indent=1) + "\n")
    for b, r in out.items():
        print(f"\n=== {b}   (bp per trade, stake-weighted; net %/yr = contribution at the 10k wallet)")
        for era in ("early", "late"):
            t = r[era]["totals_pct_yr"]
            print(f" {era}: gross {t['gross']:6.2f}  cost {t['cost']:6.2f}  net {t['net']:6.2f} %/yr   n={r[era]['all']['n']}")
        for col in ("dust", "agree", "exit_reason", "wq"):
            print(f"  by {col}:")
            for k in r["late"][col]:
                L, E = r["late"][col][k], r["early"][col].get(k, {})
                print(f"    {k:20s} late n {L['n']:4d} gross {L['gross_bp']:7.1f} cost {L['cost_bp']:6.1f} net {L['net_bp']:7.1f} "
                      f"%/yr {L['net_pct_yr']:6.2f} | early n {E.get('n', 0):4d} net {E.get('net_bp', float('nan')):7.1f} %/yr {E.get('net_pct_yr', float('nan')):6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
