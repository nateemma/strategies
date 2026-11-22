"""Descriptive: is the book costlier at the moments the width book actually enters? Round-trip cost (stake_cost.py's walk,
incl. 2 x 10 bp fee) at the depth snapshot of each entry's 15 min boundary vs the same pair's median over all snapshots.
No P&L is read.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.live_pnl.entry_cost

Entries: (a) live1's own dry-run entries (tradesv3.live_nnnc.sqlite, read-only); (b) the forward backtest record
fwd_width_b150w's entries inside the recording window. Writes research/live_pnl/entry_cost.json.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.live_pnl.stake_cost import HERE, STRAT, rows

STAKES = (150, 1000, 3000, 5000)
DB = STRAT.parents[1] / "tradesv3.live_nnnc.sqlite"


def _live() -> pd.DataFrame:
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    t = pd.read_sql("select pair, open_date, close_date from trades", c)
    c.close()
    t["T"] = pd.to_datetime(t.open_date, utc=True).dt.floor("15min")
    t["Tx"] = pd.to_datetime(t.close_date, utc=True).dt.floor("15min")
    return t.assign(source="live1")


def _fwd() -> pd.DataFrame:
    from evaluation.pool import pool

    p = json.loads((STRAT / "evaluation" / "folds" / "plan_fwd_width_b150w.json").read_text())
    t = pd.DataFrame(pool(p)["trades"])[["pair", "open_date", "close_date"]]
    t["T"] = pd.to_datetime(t.open_date, utc=True)
    t["Tx"] = pd.to_datetime(t.close_date, utc=True).dt.floor("15min")
    return t.assign(source="fwd_width_b150w")


def main() -> int:
    snap = pd.DataFrame(rows()).drop_duplicates(["pair", "T"])
    snap["T"] = pd.to_datetime(snap["T"], utc=True)
    med = snap.groupby("pair")[[f"rt_{s}" for s in STAKES]].median()
    ent = pd.concat([_live(), _fwd()], ignore_index=True)
    ent["sym"] = ent.pair.str.split("/").str[0]
    m = ent.merge(snap, left_on=["sym", "T"], right_on=["pair", "T"], how="inner", suffixes=("", "_s"))
    rng = np.random.default_rng(1)
    doc = {"entries": {k: int((ent.source == k).sum()) for k in ent.source.unique()},
           "matched_to_snapshot": {k: int((m.source == k).sum()) for k in ent.source.unique()}, "by_source": {}}
    for src in ["all", *ent.source.unique()]:
        g = m if src == "all" else m[m.source == src]
        if not len(g):
            continue
        r = {"n": int(len(g)), "pairs": g.sym.value_counts().to_dict()}
        for s in STAKES:
            d = g[f"rt_{s}"].to_numpy() - med.loc[g.sym, f"rt_{s}"].to_numpy()
            boot = [np.median(rng.choice(d, len(d))) for _ in range(2000)]
            r[str(s)] = {"entry_median_bp": round(float(np.median(g[f"rt_{s}"])), 1),
                         "pair_median_bp": round(float(np.median(med.loc[g.sym, f"rt_{s}"])), 1),
                         "excess_median_bp": round(float(np.median(d)), 1),
                         "excess_ci95": [round(float(np.percentile(boot, q)), 1) for q in (2.5, 97.5)],
                         "beyond_20_levels_share": round(float(g[f"x_{s}"].mean()), 3)}
        doc["by_source"][src] = r
    # realised-path round trip: buy walk at the entry snapshot + sell walk at the exit snapshot (+ fees)
    sx = snap[["pair", "T", *[f"sell_{s}" for s in STAKES]]].rename(columns={"pair": "sym", "T": "Tx"})
    rt = m.merge(sx, on=["sym", "Tx"], how="inner", suffixes=("", "_x"))
    doc["entry_exit_round_trip"] = {"n": int(len(rt))}
    for s in STAKES:
        v = rt[f"buy_{s}"] + rt[f"sell_{s}_x"] + 20.0
        d = (v - med.loc[rt.sym, f"rt_{s}"].to_numpy()).to_numpy()
        boot = [np.median(rng.choice(d, len(d))) for _ in range(2000)] if len(d) else [np.nan]
        doc["entry_exit_round_trip"][str(s)] = {"median_bp": round(float(np.median(v)), 1) if len(v) else None,
                                                "excess_vs_pair_median_bp": round(float(np.median(d)), 1) if len(d) else None,
                                                "excess_ci95": [round(float(np.percentile(boot, q)), 1) for q in (2.5, 97.5)]}
    print("entry->exit", json.dumps(doc["entry_exit_round_trip"]))
    (HERE / "entry_cost.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("entries", "matched_to_snapshot")}))
    for src, r in doc["by_source"].items():
        print(src, r["n"], {s: (r[str(s)]["entry_median_bp"], r[str(s)]["pair_median_bp"], r[str(s)]["excess_median_bp"],
                                r[str(s)]["excess_ci95"]) for s in STAKES})
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
    sys.exit(main())
