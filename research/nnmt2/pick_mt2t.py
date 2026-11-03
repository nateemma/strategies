"""041 MT2T standalone (research/nnmt2/mt2t/preregistration.json): per-fold entry threshold for MT2T's score
p(hit) x p(up | hit), rate-matched to MT2B's own entry signal on the fold's validation tail (no test data).

On the tail bars (each pair's validation-tail start .. fold start, volume > 0; research.hgb_sizer's tails), the target
rate is MT2B's share of bars with p(trade) >= its prediction_threshold as the loaded MT2B_fNN strategy has it
(0.80, ARO's operating point via NNMT_LR_RI; every mt2b entry has p(trade) >= 0.80); MT2T's threshold is the
(1 - rate) quantile of its score there, 4 dp. Both models are scored with the head sizer's two-pass forward pass, whose test rows must equal the committed MT2B_fNN / MT2T_fNN tables.

Writes the thresholds into evaluation/folds/plan_mt2tr.json (+ threshold_picks) and research/nnmt2/mt2t/picks.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.pick_mt2t [--folds f00 f01 ...]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from research.head_sizer import signals as HSS

STRAT = HSS.STRAT
HERE = STRAT / "research" / "nnmt2" / "mt2t"
PLAN = STRAT / "evaluation" / "folds" / "plan_mt2tr.json"
CONFIG = "user_data/strategies/config/config_wf.json"


def loaded_threshold(cls: str) -> float:
    """prediction_threshold as freqtrade loads the fold class (its generated .json over the class buy_params)."""
    from pick_threshold import _load_fold_context

    strat, _ = _load_fold_context(cls, "NNMT", CONFIG)
    strat.ft_load_hyper_params(False)  # what bot start does; the offline context alone leaves the 0.5 default
    return float(strat.prediction_threshold.value)


def tail_rows(t: pd.DataFrame, ts: dict, fold) -> pd.DataFrame:
    t = t[(t["date"] >= t["pair"].map(ts)) & (t["date"] < fold.start)]
    return t[t["volume"] > 0] if "volume" in t else t


def pick(fid: str) -> dict:
    from research.indicator_screen import harvest as H

    HSS._no_transition()
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    fold, ts = HSS.tails(fid, pairs)
    out = {"fold": fid}
    tabs = {}
    for mdl, cols in (("MT2B", ["p_trading_trade"]), ("MT2T", ["p_hit_hit", "p_signal_up"])):
        t = HSS.two_pass(f"{mdl}_{fid}", "NNMT", fold, fold.train_start)
        out[f"{mdl.lower()}_test_max_diff"] = HSS._check(t, pd.read_parquet(HSS.SIG / f"{mdl}_{fid}.parquet"), cols, mdl)
        tabs[mdl] = tail_rows(t, ts, fold)
    b, m = tabs["MT2B"], tabs["MT2T"]
    out["mt2b_threshold"] = bt = loaded_threshold(f"MT2B_{fid}")
    rate = float(np.mean(b["p_trading_trade"].to_numpy(float) >= bt))
    score = m["p_hit_hit"].to_numpy(float) * m["p_signal_up"].to_numpy(float)
    score = score[np.isfinite(score)]
    thr = round(float(np.quantile(score, 1.0 - rate)), 4)
    out |= {"target_rate": round(rate, 5), "threshold": thr,
            "achieved_rate": round(float(np.mean(score >= thr)), 5),
            "tail_rows_mt2b": int(len(b)), "tail_rows_mt2t": int(len(score)),
            "score_quantiles": {q: round(float(np.quantile(score, q)), 4) for q in (0.5, 0.9, 0.99)}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=[f"f{i:02d}" for i in range(15)])
    a = ap.parse_args(argv)
    HERE.mkdir(parents=True, exist_ok=True)
    rec = json.loads((HERE / "picks.json").read_text()) if (HERE / "picks.json").exists() else {}
    for fid in a.folds:
        rec[fid] = pick(fid)
        print(json.dumps(rec[fid]), flush=True)
        save(rec)  # per fold, so a killed run loses at most the fold in progress
    return 0


def save(rec: dict) -> None:
    (HERE / "picks.json").write_text(json.dumps(rec, indent=1))
    plan = json.loads(PLAN.read_text())
    plan["thresholds"] = {f: r["threshold"] for f, r in sorted(rec.items())}
    plan["threshold_picks"] = {f: {k: v for k, v in r.items() if k != "fold"} for f, r in sorted(rec.items())}
    PLAN.write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
