"""057e follow-up 1 (descriptive): why the q90 entry's bar-level gain only partly reached the book, by era.

For arm A (q90_b150) on f02-f14: rule bars R = gbb AND predict_gain >= the fold cut (057 card predictions, same
weights). Runs = maximal stretches of consecutive R bars per pair. For each executed trade: its signal bar's position
in its run (0 = first crossing), and the 16-bar forward return of the entered bar vs its run's mean and best bar.
Blocked = R bars with no entry because the pair already had a trade open (or the wallet/slots were full). Exits: each
trade's realised gross vs its own 16-bar forward return. CIs: 2000-draw day bootstrap (core.stats.Days).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.entry_q90.diag_transfer
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from research.atr_sizer.judge import trades
from research.entry_q90.arms import CUTS
from research.entry_q90.judge import CARD, HERE
from research.model_check.core.stats import Days
from research.model_check.diag_entries import diff_ci, gbb_flags, mean_ci
from research.zlema_target.build import FOLDS

BAR = pd.Timedelta(minutes=15)


def main() -> int:
    t = pd.read_parquet(CARD, columns=["date", "pair", "fold_key", "era", "pred__predict_gain", "fwd_ret"])
    t["date"] = pd.to_datetime(t["date"], utc=True)
    t = t[t.era.isin(["early", "late"])].copy()
    t["fold_id"] = t.fold_key.str.split("/").str[1]
    tr_of = {f["fold_id"]: f["train_timerange"] for f in json.loads((FOLDS / "plan_q90_b150.json").read_text())["folds"]}
    t["cut"] = t.fold_id.map(lambda f: CUTS[tr_of[f]])
    t = t.merge(gbb_flags(sorted(t.pair.unique())), on=["date", "pair"], how="left")
    t["R"] = t.gbb.fillna(False).astype(bool) & (t.pred__predict_gain >= t.cut)
    t = t.sort_values(["fold_id", "pair", "date"]).reset_index(drop=True)
    new_run = t.R & ~(t.groupby(["fold_id", "pair"]).R.shift(1, fill_value=False))
    t["run"] = new_run.cumsum().where(t.R)
    t["pos"] = t.groupby("run").cumcount().where(t.R)
    t["fwd_bp"] = 1e4 * t.fwd_ret
    runs = t[t.R].groupby("run").agg(run_len=("R", "size"), run_mean_bp=("fwd_bp", "mean"), run_best_bp=("fwd_bp", "max"))
    tr = trades("q90_b150")
    tr["date"] = pd.to_datetime(tr.open_date, utc=True) - BAR
    tr["hours"] = (pd.to_datetime(tr.close_date, utc=True) - pd.to_datetime(tr.open_date, utc=True)).dt.total_seconds() / 3600
    x = tr.merge(t[["date", "pair", "run", "pos", "fwd_bp", "R"]], on=["date", "pair"], how="left").merge(
        runs, left_on="run", right_index=True, how="left")
    t["entered"] = t.set_index(["date", "pair"]).index.isin(x.set_index(["date", "pair"]).index)
    out = {}
    for era in ("early", "late"):
        g, e = t[t.era == era].reset_index(drop=True), x[x.era == era]
        days = Days.of(g.date)
        r = g.fwd_bp.to_numpy(float)
        R, ent = g.R.to_numpy(), g.entered.to_numpy()
        first = (g.pos == 0).to_numpy()
        out[era] = {
            "rule_bars": int(R.sum()), "runs": int(g.run.nunique()), "trades": len(e),
            "run_len_median": float(runs.loc[g.run.dropna().unique(), "run_len"].median()),
            "rule_bar_fwd": mean_ci(days, r, R), "entered_fwd": mean_ci(days, r, ent),
            "blocked_fwd": mean_ci(days, r, R & ~ent), "entered_minus_blocked": diff_ci(days, r, ent, R & ~ent),
            "first_crossing_fwd": mean_ci(days, r, R & first), "later_in_run_fwd": mean_ci(days, r, R & ~first),
            "first_minus_later": diff_ci(days, r, R & first, R & ~first),
            "trade_pos_share_first": round(float((e.pos == 0).mean()), 4),
            "trade_vs_run": {"entered_bp": round(float(e.fwd_bp.mean()), 2), "run_mean_bp": round(float(e.run_mean_bp.mean()), 2),
                             "run_best_bp": round(float(e.run_best_bp.mean()), 2)},
            "exits": {"realised_gross_bp": round(float(1e4 * e.profit_ratio.mean()), 2),
                      "own_16bar_bp": round(float(e.fwd_bp.mean()), 2),
                      "hold_hours_median": round(float(e.hours.median()), 2),
                      "exit_reasons": e.exit_reason.value_counts(normalize=True).round(3).head(5).to_dict(),
                      "by_reason_gross_bp": (1e4 * e.groupby("exit_reason").profit_ratio.mean()).round(1).to_dict(),
                      "by_reason_16bar_bp": e.groupby("exit_reason").fwd_bp.mean().round(1).to_dict()}}
    (HERE / "diag_transfer.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
