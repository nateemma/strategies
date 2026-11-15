"""056: fold plans for the ZLEMA-target NNPredict arms (purged windows, own models). Runs nothing.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.build

Windows = plan_nnp_lstm_ind_default's 15 test folds; each train_timerange ends 1 day before test_start (040 T053
purge; the 16-bar target needs 4 h). Each arm trains its own weights (saved_data/<class>_fNN); no model_source.
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
FOLDS = STRAT / "evaluation" / "folds"
SRC = "plan_nnp_lstm_ind_default.json"
ARMS = {"tgt_raw16": "NNP_TGT_RAW16", "tgt_zl12_16": "NNP_TGT_ZL12_16", "tgt_zl24_16": "NNP_TGT_ZL24_16"}
PURGE_DAYS = 1


def plan(rid: str, cls: str) -> dict:
    sys.path.insert(0, str(STRAT / "evaluation"))
    from foldplan import validate_plan

    sp = json.loads((FOLDS / SRC).read_text())
    p = {k: v for k, v in sp.items() if k not in ("folds", "note", "validated", "validation_errors")}
    p.update(run_id=rid, base_strategy=cls, derived_from=SRC, train_purge_days=PURGE_DAYS,
             note=f"056 ZLEMA-target NNPredict arm {rid} (research/zlema_target/preregistration.json)")
    p["folds"] = []
    for f in sp["folds"]:
        ts = date.fromisoformat(f["test_start"])
        stop = ts - timedelta(days=PURGE_DAYS)
        p["folds"].append({**{k: f[k] for k in ("fold_id", "train_start", "test_start", "test_end", "test_timerange",
                                                 "test_days")},
                           "train_end": stop.isoformat(),
                           "train_timerange": f"{f['train_timerange'].split('-')[0]}-{stop:%Y%m%d}",
                           "strategy_class": f"{cls}_{f['fold_id']}",
                           "model_dir": f"user_data/strategies/saved_data/{cls}_{f['fold_id']}",
                           "arm_tag": f"{rid}_{f['fold_id']}", "status": "planned"})
    err = validate_plan(p)
    if err:
        raise SystemExit(f"REFUSED: {rid}: {err}")
    p["validated"], p["validation_errors"] = True, []
    return p


def main() -> int:
    for rid, cls in ARMS.items():
        p = plan(rid, cls)
        (FOLDS / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
        print(rid, len(p["folds"]), p["folds"][0]["train_timerange"], p["folds"][-1]["train_timerange"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
