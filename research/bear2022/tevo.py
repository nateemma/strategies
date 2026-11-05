"""2022 bear-market check for mt2tevo (user request 2026-11-04; DESCRIPTIVE, as research/bear2022/summary.py):
NNMT2_LR_RI_TBE_EVO trained once on 2023-01-02..2026-09-07, tested on the four 2022 quarters
(evaluation/folds/plan_y22tevo.json). The four quarter folds share one model key, so one model.

  train   generate Y22TEVO_f00 and train it (run_folds' own generate_fold / train_fold); no backtest
  pick    mt2tevo's threshold rule (research.nnmt2.pick_mt2t + mt2tev.pick) on this model's own validation tail
          (last 20% of each pair's 2023-01-02..2026-09-07 candles, volume > 0; no 2022 bar): target rate = Y22B's
          share of tail bars with p(trade) >= its loaded threshold, threshold = (1 - rate) quantile of EV, 6 dp; the
          same threshold for every quarter -> plan_y22tevo.json thresholds + research/bear2022/tevo_pick.json

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.tevo train|pick
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]
PLAN = STRAT / "evaluation" / "folds" / "plan_y22tevo.json"
OUT = Path(__file__).resolve().parent / "tevo_pick.json"
TRAIN = ("2023-01-02", "2026-09-07")


def train() -> int:
    import run_folds as RF

    plan = json.loads(PLAN.read_text())
    f = plan["folds"][0]
    params = json.loads((RF.ROOT / plan["params_snapshot"]).read_text())
    RF.generate_fold(f, plan["base_strategy"], plan["family"], params, seed=1)
    if RF.fold_has_model(f, plan["base_strategy"], plan["config"], 1):
        print("model already present")
        return 0
    RF.train_fold(f, plan["family"], 1, plan["config"])  # its return checks saved_data/<cls>; weights live by key
    ok = RF.fold_has_model(f, plan["base_strategy"], plan["config"], 1)
    print("model OK" if ok else "*** NO MODEL ARTEFACT")
    return 0 if ok else 1


def pick() -> int:
    from research.head_sizer import signals as HSS
    from research.hgb_sizer import signals as HS
    from research.indicator_screen import harvest as H
    from research.indicator_screen import windows as W
    from research.nnmt2.mt2tev import _ev
    from research.nnmt2.pick_mt2t import loaded_threshold, tail_rows
    from research.nnnc_framework.signals import fold_table
    import types

    HSS._no_transition()
    a, b = (pd.Timestamp(x, tz="UTC") for x in TRAIN)
    fold = W.Window("y22", "test", "late", b, b, a, b)  # "start" = the end of training: the tail ends there
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    t = HS.tail_starts(types.SimpleNamespace(pairs=pairs), fold, HS.raw_dates(pairs))
    ts = {pairs[k]: v for k, v in t.items()}
    tabs = {}
    for cls in ("Y22B_f00", "Y22TEVO_f00"):
        tab = fold_table(cls, f"{a:%Y%m%d}-{b:%Y%m%d}", "NNMT")
        tab["date"] = pd.to_datetime(tab["date"], utc=True)
        tabs[cls] = tail_rows(tab, ts, fold).reset_index(drop=True)
    bt = loaded_threshold("Y22B_f00")
    rate = float(np.mean(tabs["Y22B_f00"]["p_trading_trade"].to_numpy(float) >= bt))
    ev = _ev(tabs["Y22TEVO_f00"], {})
    ev = ev[np.isfinite(ev)]
    thr = round(float(np.quantile(ev, 1.0 - rate)), 6)
    rec = {"tail_starts": {p: str(v) for p, v in ts.items()}, "tail_end": str(b), "y22b_threshold": bt,
           "target_rate": round(rate, 5), "threshold": thr, "achieved_rate": round(float(np.mean(ev >= thr)), 5),
           "tail_rows_y22b": int(len(tabs["Y22B_f00"])), "tail_rows": int(len(ev)),
           "share_ev_positive": round(float(np.mean(ev > 0)), 5),
           "ev_quantiles": {q: round(float(np.quantile(ev, q)), 6) for q in (0.5, 0.9, 0.99)}}
    OUT.write_text(json.dumps(rec, indent=1))
    plan = json.loads(PLAN.read_text())
    plan["thresholds"] = {f["fold_id"]: thr for f in plan["folds"]}
    plan["threshold_picks"] = {"all": {k: v for k, v in rec.items() if k != "tail_starts"}}
    PLAN.write_text(json.dumps(plan, indent=2))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"train": train, "pick": pick}[sys.argv[1]]())
