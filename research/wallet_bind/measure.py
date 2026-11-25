"""How often does free balance bind in an existing book? Measured from the trade logs only (no backtests).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.wallet_bind.measure [run_id ...]

freqtrade (wallets.py): available = (wallet + realised P&L) * tradable_balance_ratio - open stakes. An entry is
SKIPPED when available < the config stake_amount (get_trade_stake_amount raises), and a sized stake above available is
CLIPPED to it (validate_stake_amount). Per fold (each fold is its own backtest from dry_run_wallet) this replays the
trade log and reports
  clipped          share of entries whose stake == the balance left at entry (within 0.2%)
  saturated_bars   entry bars that ended with a free slot but available < stake_amount (further signals refused);
                   a refused signal itself leaves no trace in the log, so this counts the moments, not the refusals
Approximations: profit is booked at close_date, held-pair adds count at full final stake from the open.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
ROOT = STRAT.parents[1]
FOLDS = STRAT / "evaluation" / "folds"


def measure(rid: str) -> dict | None:
    from evaluation.fingerprint import load_config
    from evaluation.pool import pool

    plan = json.loads((FOLDS / f"plan_{rid}.json").read_text())
    p = pool(plan)
    if p["folds_missing"] or not p["trades"]:
        return None
    cfg = load_config(ROOT / plan["config"])
    W, S = float(cfg["dry_run_wallet"]), float(cfg["stake_amount"])
    R, M = float(cfg.get("tradable_balance_ratio", 1.0)), int(cfg["max_open_trades"])
    t = pd.DataFrame(p["trades"])
    t["o"], t["c"] = pd.to_datetime(t.open_date, utc=True), pd.to_datetime(t.close_date, utc=True)
    t["s"], t["pl"] = t.stake_amount.astype(float), t.profit_abs.astype(float)
    clipped = sat = sat_bars = 0.0
    n = 0
    for f in plan["folds"]:
        g = t[t.fold_id == f["fold_id"]].sort_values("o", kind="stable")
        if g.empty:
            continue
        # entry bars in time order; on one bar freqtrade enters one pair after another, each drawing down the balance
        for o, bar in g.groupby("o", sort=True):
            done = g[g.c <= o]
            opn = g[(g.o < o) & (g.c > o)]
            avail = (W + done.pl.sum()) * R - opn.s.sum()
            k = len(opn)
            for _, r in bar.iterrows():
                clipped += abs(r.s - avail) <= max(1.0, 0.002 * avail) and r.s < S * 2   # stake == what was left
                avail -= r.s
                k += 1
                n += 1
            sat_bars += 1
            # the bar ended with a free slot but too little balance for another entry: any further signal was refused
            if k < M and avail < S:
                sat += 1
    return {"wallet": W, "stake": S, "max_open": M, "trades": n, "entry_bars": int(sat_bars),
            "clipped": round(clipped / n, 4), "saturated_bars": int(sat),
            "saturated_share": round(sat / sat_bars, 4)}
    return {"wallet": W, "stake": S, "max_open": M, "trades": n, "clipped": round(clipped / n, 4),
            "blocked_h": round(blocked, 1), "blocked_pct": round(100 * blocked / span, 2)}


def main(argv) -> int:
    rids = argv or sorted(p.name[len("results_"):-len("_seed1.json")] for p in FOLDS.glob("results_*_seed1.json"))
    out = {}
    for rid in rids:
        try:
            r = measure(rid)
        except Exception as e:  # noqa: BLE001 -- old plans with other layouts are skipped and listed
            r = {"error": f"{type(e).__name__}: {e}"[:160]}
        if r is not None:
            out[rid] = r
            print(rid, r, flush=True)
    (Path(__file__).parent / "wallet_bind.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
    raise SystemExit(main(sys.argv[1:]))
