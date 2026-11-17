"""057 M2 (preregistration_scaler.json): the f08 per-fold main scaler, its strategy class, the training plan and the
stake-150 bwv arm on its weights. --run trains f08 once, then backtests the arm (one process at a time).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check.build_scaler          # build
    zsh -ic '... -m research.model_check.build_scaler --run'                                     # train + backtest
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys

from research.atr_sizer.build import B150
from research.atr_sizer.build import HERE as ATR
from research.book_gates.arms_volreg import C1
from research.burst_sizer.run import busy
from research.model_check.scaler_shift import HERE, STRAT, pooled, ts
from research.zlema_oracle import zo
from research.zlema_target.build import FOLDS
from sklearn.preprocessing import RobustScaler


PREREG = HERE / "preregistration_scaler.json"
SRC = "plan_tgt_raw16.json"
NAME = "main_scaler_fs_f08"
CLS, ARM_CLS = "NNP_TGT_RAW16_FS08", "NNP_TGT_RAW16_BWV_FS08"
TRAIN, ARM = "tgt_raw16_fs08", "bwv_fs08"


def scaler() -> None:
    g = pickle.load(open(STRAT / "saved_data" / "main_scaler.pkl", "rb"))
    cols = list(g.feature_names_in_)
    f = next(x for x in json.loads((FOLDS / SRC).read_text())["folds"] if x["fold_id"] == "f08")
    a, b = f["train_timerange"].split("-")
    d = pooled(cols)
    s = RobustScaler(quantile_range=g.quantile_range).fit(d.loc[(d.date >= ts(a)) & (d.date <= ts(b, True)), cols])
    with open(STRAT / "saved_data" / f"{NAME}.pkl", "wb") as fh:
        pickle.dump(s, fh)
    print(NAME, dict(zip(cols, s.center_.round(5))), dict(zip(cols, s.scale_.round(5))))


def classes() -> None:
    head = "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
    imp = "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
    (STRAT / "NNPredict" / f"{CLS}.py").write_text(
        head + '"""057 M2: tgt_raw16 with the f08 per-fold main scaler (research/model_check/build_scaler.py; GENERATED)."""\n\n'
        + imp + "from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402\n\n\n"
        f'class {CLS}(NNP_TGT_RAW16):\n    main_scaler_name = "{NAME}"\n')
    bw = json.loads((ATR / "bw_cuts.json").read_text())
    tr = next(x for x in json.loads((FOLDS / SRC).read_text())["folds"] if x["fold_id"] == "f08")["train_timerange"]
    log = 'str(Path(__file__).resolve().parents[1] / "research" / "atr_sizer" / "logs" / "bwv_fs08.jsonl")'
    (STRAT / "NNPredict" / f"{ARM_CLS}.py").write_text(
        head + '"""057 M2: the 056q bb_width + volreg book on the f08 per-fold-scaler weights (GENERATED)."""\n\n'
        + imp + "from _atr_sizer import AtrSizerMixin  # noqa: E402\n"
        f"from {CLS} import {CLS}  # noqa: E402\n\n\n"
        f"class {ARM_CLS}(AtrSizerMixin, {CLS}):\n    ATR_CUTS = {{{tr!r}: {bw[tr]!r}}}\n    ATR_LOG = {log}\n"
        f'    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "bbw_volreg"\n    VOLREG_CUT = {C1!r}\n')


def plans() -> None:
    sys.path.insert(0, str(STRAT / "evaluation"))
    from foldplan import validate_plan

    sp = json.loads((FOLDS / SRC).read_text())
    f = next(x for x in sp["folds"] if x["fold_id"] == "f08")
    base = {k: v for k, v in sp.items() if k not in ("folds", "note", "validated", "validation_errors", "model_source")}
    for rid, cls, cfg, src in ((TRAIN, CLS, sp["config"], None), (ARM, ARM_CLS, B150, CLS)):
        p = {**base, "run_id": rid, "base_strategy": cls, "derived_from": SRC, "config": cfg,
             "note": f"057 M2 {rid} (research/model_check/preregistration_scaler.json)"}
        if src:
            p["model_source"] = src
        p["folds"] = [{**{k: f[k] for k in ("fold_id", "train_start", "train_end", "test_start", "test_end",
                                             "test_timerange", "test_days", "train_timerange")},
                       "strategy_class": f"{cls}_f08", "model_dir": f"user_data/strategies/saved_data/{CLS}_f08",
                       "arm_tag": f"{rid}_f08", "status": "planned"}]
        err = validate_plan(p)
        if err:
            raise SystemExit(f"REFUSED: {rid}: {err}")
        p["validated"], p["validation_errors"] = True, []
        (FOLDS / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
        print("plan", rid, cls)


def run() -> int:
    bad = []
    if not subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
                          text=True).stdout.strip() or subprocess.run(
            ["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True, text=True).stdout.strip():
        bad.append(f"{PREREG.name} is not committed and clean")
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        bad.append("FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: run under `zsh -ic`")
    if busy():
        bad.append(f"another heavy job is running: {busy()}")
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    strict = {**os.environ, "PYTHONPATH": "user_data/strategies", "FT_MODEL_EVAL_STRICT": "1"}
    train = {k: v for k, v in strict.items() if k != "FT_MODEL_EVAL_STRICT"}
    for rid, env in ((TRAIN, train), (ARM, strict)):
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
    scaler()
    classes()
    plans()
