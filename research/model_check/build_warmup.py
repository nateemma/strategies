"""057 M3 (preregistration_warmup.json): the 4,096-bar warm-up arms on the existing tgt_raw16 f08 weights.
Build writes the bwv class and the two f08 plans; --run backtests both strictly (never trains), one at a time.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check.build_warmup          # build
    zsh -ic '... -m research.model_check.build_warmup --run'                                     # backtest
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from research.atr_sizer.build import B150, HERE as ATR
from research.book_gates.arms_volreg import C1
from research.model_check.core.busy import require_heavy_ok
from research.model_check.scaler_shift import HERE, STRAT
from research.zlema_oracle import zo
from research.zlema_target.build import FOLDS

PREREG = HERE / "preregistration_warmup.json"
SRC, SOURCE = "plan_tgt_raw16.json", "NNP_TGT_RAW16"
CLS, ARM_CLS = "NNP_TGT_RAW16_WU", "NNP_TGT_RAW16_BWV_WU"
CTL, ARM = "tgt_raw16_wu", "bwv_wu"


def classes() -> None:
    bw = json.loads((ATR / "bw_cuts.json").read_text())
    tr = next(x for x in json.loads((FOLDS / SRC).read_text())["folds"] if x["fold_id"] == "f08")["train_timerange"]
    log = 'str(Path(__file__).resolve().parents[1] / "research" / "atr_sizer" / "logs" / "bwv_wu.jsonl")'
    (STRAT / "NNPredict" / f"{ARM_CLS}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        '"""057 M3: the 056q bb_width + volreg book with a 4,096-bar inference warm-up (GENERATED)."""\n\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        "from _atr_sizer import AtrSizerMixin  # noqa: E402\n"
        f"from {CLS} import {CLS}  # noqa: E402\n\n\n"
        f"class {ARM_CLS}(AtrSizerMixin, {CLS}):\n    ATR_CUTS = {{{tr!r}: {bw[tr]!r}}}\n    ATR_LOG = {log}\n"
        f'    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "bbw_volreg"\n    VOLREG_CUT = {C1!r}\n')


def plans() -> None:
    sys.path.insert(0, str(STRAT / "evaluation"))
    from foldplan import validate_plan

    sp = json.loads((FOLDS / SRC).read_text())
    f = next(x for x in sp["folds"] if x["fold_id"] == "f08")
    base = {k: v for k, v in sp.items() if k not in ("folds", "note", "validated", "validation_errors")}
    for rid, cls, cfg in ((CTL, CLS, sp["config"]), (ARM, ARM_CLS, B150)):
        p = {**base, "run_id": rid, "base_strategy": cls, "derived_from": SRC, "config": cfg, "model_source": SOURCE,
             "note": f"057 M3 {rid} (research/model_check/preregistration_warmup.json)"}
        p["folds"] = [{**{k: f[k] for k in ("fold_id", "train_start", "train_end", "test_start", "test_end",
                                             "test_timerange", "test_days", "train_timerange")},
                       "strategy_class": f"{cls}_f08", "model_dir": f"user_data/strategies/saved_data/{SOURCE}_f08",
                       "arm_tag": f"{rid}_f08", "status": "planned"}]
        err = validate_plan(p)
        if err:
            raise SystemExit(f"REFUSED: {rid}: {err}")
        p["validated"], p["validation_errors"] = True, []
        (FOLDS / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
        print("plan", rid, cls)


def run() -> int:
    require_heavy_ok(PREREG)
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        print("REFUSED: FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: run under `zsh -ic`")
        return 2
    env = {**os.environ, "PYTHONPATH": "user_data/strategies", "FT_MODEL_EVAL_STRICT": "1"}
    for rid in (CTL, ARM):
        print(f"== {rid}", flush=True)
        rc = subprocess.run([str(zo.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", str((FOLDS / f"plan_{rid}.json").relative_to(zo.ROOT))], cwd=zo.ROOT, env=env).returncode
        if rc:
            print(f"{rid}: run_folds rc {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    if "--run" in sys.argv:
        sys.exit(run())
    classes()
    plans()
