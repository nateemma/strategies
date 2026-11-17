"""057 entry diagnosis (user 2026-11-17, option 2; descriptive, nothing judged): where does NNPredict tgt_raw16's
entry lose the model's ranking?

The card showed skill over all bars (rank IC .059 / .071) but weaker skill on the strategy's candidate bars, and a top
prediction decile that clears 10 bp in both eras. NNPredict's entry is `model_buy AND gbb trigger`
(utils/EntryFramework.get_entry_conditions, ENTRY_MODE trigger_and_model). Layers, per era (early f02-f07, late
f08-f14; f15 reported):

  L0 all bars                      mean realised 16-bar forward return (gross bp) by prediction decile (within fold)
  L1 gbb trigger bars              share of bars; return; split by prediction decile; top-decile bars with vs
                                   without the trigger
  L2 candidates (model AND gbb)    their decile distribution; return; candidates vs trigger-only bars (gbb fired, the
                                   model said no) = what the model adds inside the trigger
  L3 executed trades (ctl_b150)    which candidates trade (slots, one per pair): executed vs not-executed candidates'
                                   16-bar return; executed trades' realised net5 vs their own 16-bar return (exits)

Instrument check: every candidate must be a gbb bar (the reconstruction of the trigger matches the strategy's).
CIs: 2,000-draw calendar-day bootstrap of means / differences (core.stats.Days).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check.diag_entries
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from research.atr_sizer.judge import trades
from research.model_check.core.stats import Days, ci
from research.model_check.core.spec import get_adapter
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "nnpredict__NNP_TGT_RAW16__tgt_raw16"
OUT = HERE / "diag_entries.json"


def gbb_flags(pairs: list[str]) -> pd.DataFrame:
    """the gbb trigger on the strategy's own (unscaled) indicator frame, gap-filled as freqtrade loads it."""
    from freqtrade.data.history import load_pair_history
    from research.model_check.core.folds import load_plan
    from research.outcomes import triggers as T
    from utils.DataframePopulator import DatasetType

    ad = get_adapter("nnpredict")
    plan = load_plan("tgt_raw16")
    strat, cfg = ad._context(ad._any_fold_class(plan), ad._config(plan))
    strat.iteration_init()
    strat.training_needed = False
    T.ensure_builtins()
    out = []
    for p in pairs:
        df = load_pair_history(p, cfg["timeframe"], Path(cfg["datadir"]), fill_up_missing=True, data_format="feather")
        df = strat.dataframePopulator.add_indicators(strat.check_precision_columns(df), dataset_type=DatasetType.MINIMAL)
        df = strat.add_additional_indicators(df)
        out.append(pd.DataFrame({"date": pd.to_datetime(df["date"], utc=True), "pair": p,
                                 "gbb": T.evaluate("gbb", df).to_numpy(bool)}))
    return pd.concat(out, ignore_index=True)


def mean_ci(days: Days, x: np.ndarray, m: np.ndarray) -> dict:
    ok = m & np.isfinite(x)
    if ok.sum() < 3:
        return {"n": int(ok.sum()), "mean_bp": None, "ci": [None, None]}
    d = days.subset(ok)
    s = d.sums(np.column_stack([np.ones(ok.sum()), x[ok]]))
    tot, dr = s.sum(axis=0), d.W @ s
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"n": int(ok.sum()), "mean_bp": round(float(tot[1] / tot[0]), 3), "ci": ci(dr[:, 1] / dr[:, 0])}


def diff_ci(days: Days, x: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """mean(x | a) - mean(x | b) on the same day draws."""
    oka, okb = a & np.isfinite(x), b & np.isfinite(x)
    if oka.sum() < 3 or okb.sum() < 3:
        return {"diff_bp": None, "ci": [None, None]}
    sa = days.subset(oka).sums(np.column_stack([np.ones(oka.sum()), x[oka]]))
    sb = days.subset(okb).sums(np.column_stack([np.ones(okb.sum()), x[okb]]))
    W = days.W
    with np.errstate(invalid="ignore", divide="ignore"):
        dr = (W @ sa)[:, 1] / (W @ sa)[:, 0] - (W @ sb)[:, 1] / (W @ sb)[:, 0]
    return {"diff_bp": round(float(sa[:, 1].sum() / sa[:, 0].sum() - sb[:, 1].sum() / sb[:, 0].sum()), 3), "ci": ci(dr)}


def era_block(g: pd.DataFrame, ex: pd.DataFrame) -> dict:
    days = Days.of(g["date"])
    r = 1e4 * g["fwd_ret"].to_numpy(float)
    dec, gbb, cand = g["decile"].to_numpy(), g["gbb"].to_numpy(bool), g["candidate"].to_numpy(bool)
    exe = g["executed"].to_numpy(bool)
    top = dec == 10
    allm = np.ones(len(g), bool)
    out = {"n_bars": len(g), "share_gbb": round(float(gbb.mean()), 4), "share_candidate": round(float(cand.mean()), 4),
           "candidates_not_gbb": int((cand & ~gbb).sum()),
           "L0_all": mean_ci(days, r, allm), "L0_top_decile": mean_ci(days, r, top),
           "L0_by_decile_bp": [mean_ci(days, r, dec == k)["mean_bp"] for k in range(1, 11)],
           "L1_gbb": mean_ci(days, r, gbb), "L1_gbb_by_decile_bp": [mean_ci(days, r, gbb & (dec == k))["mean_bp"]
                                                                  for k in range(1, 11)],
           "L1_top_with_gbb": mean_ci(days, r, top & gbb), "L1_top_without_gbb": mean_ci(days, r, top & ~gbb),
           "L1_top_gbb_minus_top_nogbb": diff_ci(days, r, top & gbb, top & ~gbb),
           "L2_candidate": mean_ci(days, r, cand),
           "L2_candidate_decile_share": [round(float((cand & (dec == k)).sum() / max(cand.sum(), 1)), 4)
                                         for k in range(1, 11)],
           "L2_gbb_only_model_no": mean_ci(days, r, gbb & ~cand),
           "L2_model_adds_inside_gbb": diff_ci(days, r, cand, gbb & ~cand),
           "L2_candidate_minus_top_decile": diff_ci(days, r, cand, top),
           "L3_executed": mean_ci(days, r, exe), "L3_candidate_not_executed": mean_ci(days, r, cand & ~exe),
           "L3_executed_minus_not": diff_ci(days, r, exe, cand & ~exe),
           "L3_executed_decile_share": [round(float((exe & (dec == k)).sum() / max(exe.sum(), 1)), 4)
                                        for k in range(1, 11)]}
    if len(ex):
        out["L3_trades"] = {"n": len(ex), "realised_gross_bp_mean": round(float(1e4 * ex["profit_ratio"].mean()), 3),
                            "own_16bar_fwd_bp_mean": round(float(ex["fwd_bp"].mean()), 3),
                            "net5_sum": round(float(ex["net5"].sum()), 2),
                            "hold_hours_median": round(float(ex["hours"].median()), 2)}
    for state in ("bbw_hi", "volreg_on"):
        col = f"state__{state}"
        if col in g:
            s = g[col].astype("boolean").fillna(False).to_numpy(bool)
            out[f"by_{state}"] = {str(v): {"candidate": mean_ci(days, r, cand & (s == v)),
                                           "top_decile": mean_ci(days, r, top & (s == v)),
                                           "gbb": mean_ci(days, r, gbb & (s == v)),
                                           "candidate_share_of_bars": round(float((cand & (s == v)).sum()
                                                                                  / max((s == v).sum(), 1)), 4)}
                                  for v in (True, False)}
    return out


def main() -> int:
    t = pd.read_parquet(RUN / "table.parquet")
    t["date"] = pd.to_datetime(t["date"], utc=True)
    t = t[t["era"] != "excluded"].copy()
    t["decile"] = 0
    for _, idx in t.groupby("fold_key").indices.items():
        p = t["pred__predict_gain"].to_numpy(float)[idx]
        t.iloc[idx, t.columns.get_loc("decile")] = (np.minimum((rankdata(p) - 1) * 10 // len(p), 9) + 1).astype(int)
    t = t.merge(gbb_flags(sorted(t["pair"].unique())), on=["date", "pair"], how="left")
    t["gbb"] = t["gbb"].fillna(False).astype(bool)
    ex = trades("ctl_b150")
    ex["sig"] = pd.to_datetime(ex["open_date"], utc=True) - pd.Timedelta(minutes=15)
    ex["hours"] = (pd.to_datetime(ex["close_date"], utc=True) - pd.to_datetime(ex["open_date"], utc=True)
                   ).dt.total_seconds() / 3600
    key = ex[["pair", "sig"]].rename(columns={"sig": "date"}).assign(executed=True).drop_duplicates()
    t = t.merge(key, on=["date", "pair"], how="left")
    t["executed"] = t["executed"].fillna(False).astype(bool)
    ex = ex.merge(t[["date", "pair", "fwd_ret"]].rename(columns={"date": "sig"}), on=["sig", "pair"], how="left")
    ex["fwd_bp"] = 1e4 * ex["fwd_ret"]
    ex["era"] = np.where(ex.fold_id.isin([f"f0{i}" for i in range(2, 8)]), "early", "late")
    doc = {"executed_not_candidate": int((t["executed"] & ~t["candidate"]).sum()),
           "executed_matched": int(t["executed"].sum()), "ctl_b150_trades": int(len(ex)),
           "eras": {era: era_block(g.reset_index(drop=True), ex[ex.era == era] if era in ("early", "late") else ex[:0])
                    for era, g in t.groupby("era")}}
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(doc, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
