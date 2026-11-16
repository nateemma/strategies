"""056p (preregistration_f15.json): the blind forward fold f15. Builds cuts, arm classes and plans; --run runs them.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.forward            # build
    zsh -ic '... -m research.atr_sizer.forward --run'                                       # train + backtest

--run refuses unless the pre-registration is committed and clean, the JWT env is set, and nothing heavy is running.
It trains tgt_raw16 f15 once (stake-900 control plan), then backtests every stake-150 arm on those weights.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from research.atr_sizer.bbw import bb_width, look
from research.atr_sizer.build import B150, HERE, SOURCE, SRC, write_class
from research.burst_sizer.run import busy
from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target import sizer as S
from research.zlema_target.build import FOLDS, STRAT

PREREG = HERE / "preregistration_f15.json"
TR = "20210101-20260906"
F15 = {"fold_id": "f15", "train_start": "2021-01-01", "train_end": "2026-09-06", "test_start": "2026-09-07",
       "test_end": "2026-11-16", "test_timerange": "20260907-20261116", "test_days": 70, "train_timerange": TR}
ANCHOR = pd.Timestamp("2026-09-07", tz="UTC") - pd.Timedelta(minutes=15 * I.H)
CTL900 = "tgt_raw16_f15"
#: run id -> (class, extra class body); {bw} / {atr} are filled with the f15 cuts
ARMS = {
    "ctl15": ("NNP_TGT_RAW16_F15_CTL", "    ATR_WEIGHTS = (1.0, 1.0)\n"),
    "bwf15": ("NNP_TGT_RAW16_F15_BWF", '    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "bbw"\n'),
    "bwa15": ("NNP_TGT_RAW16_F15_BWA", '    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "both"\n    BW_CUTS = {bwd}\n'),
    **{f"plw{k:02d}_15": (f"NNP_TGT_RAW16_F15_PLW{k:02d}", '    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "placebo"\n'
                          f'    ATR_PLACEBO_SHARE = 0.37\n    ATR_PLACEBO_SEED = {300 + k}\n') for k in range(1, 11)},
    **{f"plb{k:02d}_15": (f"NNP_TGT_RAW16_F15_PLB{k:02d}", '    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "placebo"\n'
                          f'    ATR_PLACEBO_SHARE = 0.25\n    ATR_PLACEBO_SEED = {400 + k}\n') for k in range(1, 11)},
}


def cuts_f15() -> dict:
    d, _ = S.frame()                                             # 056i rule
    atr = float(d.loc[d["date"] < ANCHOR, "atr_pct_roll"].dropna().median())
    cand = P.candidates("nnp", "raw_h16")                        # 056m rule
    cand["pair"] = cand["pair"].str.replace("_", "/")
    cand = cand[cand.fold != "f00"].reset_index(drop=True)
    bw = {p: bb_width(p) for p in cand.pair.unique()}
    v, ix = look(bw, cand, "date")
    cand.loc[ix, "bb_width"] = v
    bwc = float(cand.loc[cand["date"] < ANCHOR, "bb_width"].median())
    return {"train_timerange": TR, "anchor": str(ANCHOR), "atr_cut": round(atr, 8), "bw_cut": round(bwc, 5),
            "n_candidates": int((cand["date"] < ANCHOR).sum()), "last_candidate": str(cand["date"].max())}


def plan(rid: str, cls: str, config: str, model_source: str | None) -> dict:
    sys.path.insert(0, str(STRAT / "evaluation"))
    from foldplan import validate_plan

    sp = json.loads((FOLDS / SRC).read_text())
    p = {k: v for k, v in sp.items() if k not in ("folds", "note", "validated", "validation_errors")}
    p.update(run_id=rid, base_strategy=cls, derived_from=SRC, config=config, data_end="2026-11-16",
             note=f"056p blind forward fold f15 arm {rid} (research/atr_sizer/preregistration_f15.json)")
    if model_source:
        p["model_source"] = model_source
    p["folds"] = [{**F15, "strategy_class": f"{cls}_f15", "model_dir": f"user_data/strategies/saved_data/{SOURCE}_f15",
                   "arm_tag": f"{rid}_f15", "status": "planned"}]
    err = validate_plan(p)
    if err:
        raise SystemExit(f"REFUSED: {rid}: {err}")
    p["validated"], p["validation_errors"] = True, []
    return p


def build() -> int:
    c = cuts_f15()
    (HERE / "cuts_f15.json").write_text(json.dumps(c, indent=1) + "\n")
    print(json.dumps(c))
    p = plan(CTL900, SOURCE, json.loads((FOLDS / SRC).read_text())["config"], None)
    (FOLDS / f"plan_{CTL900}.json").write_text(json.dumps(p, indent=1) + "\n")
    for rid, (cls, body) in ARMS.items():
        cut = {TR: c["bw_cut"] if rid == "bwf15" else c["atr_cut"]}
        write_class(cls, body.replace("{bwd}", repr({TR: c["bw_cut"]})), cut, rid)
        (FOLDS / f"plan_{rid}.json").write_text(json.dumps(plan(rid, cls, B150, SOURCE), indent=1) + "\n")
        print(rid, cls)
    return 0


def run() -> int:
    bad = []
    if not subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
                          text=True).stdout.strip() or subprocess.run(
            ["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True, text=True).stdout.strip():
        bad.append("preregistration_f15.json is not committed and clean")
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        bad.append("FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: run under `zsh -ic`")
    if busy():
        bad.append(f"another heavy job is running: {busy()}")
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    strict = {**os.environ, "PYTHONPATH": "user_data/strategies", "FT_MODEL_EVAL_STRICT": "1"}
    train = {k: v for k, v in strict.items() if k != "FT_MODEL_EVAL_STRICT"}   # only CTL900 may train
    for rid in [CTL900, *ARMS]:
        print(f"== {rid}", flush=True)
        env = train if rid == CTL900 else strict
        rc = subprocess.run([str(zo.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", str((FOLDS / f"plan_{rid}.json").relative_to(zo.ROOT))], cwd=zo.ROOT,
                            env=env).returncode
        if rc:
            print(f"{rid}: run_folds rc {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(run() if "--run" in sys.argv else build())
