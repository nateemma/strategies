"""056q arms (preregistration_volreg_arm.json): build classes + plans; --run runs them one process at a time.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.book_gates.arms_volreg          # build
    zsh -ic '... -m research.book_gates.arms_volreg --run'                                     # backtest
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from research.atr_sizer import forward as FW
from research.atr_sizer.build import B150, FOLDS_J, HERE as ATR, SOURCE, plan, write_class
from research.book_gates.screen_volreg import CUTS, HERE
from research.burst_sizer.run import busy
from research.zlema_oracle import zo
from research.zlema_target.build import FOLDS

PREREG = HERE / "preregistration_volreg_arm.json"
C1 = CUTS["C1"]
RUNS = {
    "bwv_b150": ("NNP_TGT_RAW16_BWV_B150", FOLDS_J, f'    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "bbw_volreg"\n    VOLREG_CUT = {C1!r}\n'),
    **{f"plv{k:02d}_b150": (f"NNP_TGT_RAW16_PLV{k:02d}_B150", FOLDS_J,
                            '    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "bbw_placebo"\n    ATR_PLACEBO_SHARE = 0.25\n'
                            f'    ATR_PLACEBO_SEED = {500 + k}\n') for k in range(1, 11)},
    "nul_b150": ("NNP_TGT_RAW16_NULV_B150", ("f08",),
                 '    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "bbw_volreg"\n    VOLREG_CUT = float("-inf")\n'),
}
F15 = ("bwv15", "NNP_TGT_RAW16_F15_BWV", f'    ATR_WEIGHTS = (1.0, 0.0)\n    ATR_SOURCE = "bbw_volreg"\n    VOLREG_CUT = {C1!r}\n')


def build() -> int:
    bw = json.loads((ATR / "bw_cuts.json").read_text())
    for rid, (cls, folds, body) in RUNS.items():
        write_class(cls, body, bw, rid)
        (FOLDS / f"plan_{rid}.json").write_text(json.dumps(plan(rid, cls, folds, B150), indent=1) + "\n")
        print(rid, cls, len(folds))
    rid, cls, body = F15
    c = json.loads((ATR / "cuts_f15.json").read_text())
    write_class(cls, body, {FW.TR: c["bw_cut"]}, rid)
    (FOLDS / f"plan_{rid}.json").write_text(json.dumps(FW.plan(rid, cls, B150, SOURCE), indent=1) + "\n")
    print(rid, cls)
    return 0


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
    env = {**os.environ, "PYTHONPATH": "user_data/strategies", "FT_MODEL_EVAL_STRICT": "1"}
    for rid in ["nul_b150", *[r for r in RUNS if r != "nul_b150"], F15[0]]:   # the null first
        print(f"== {rid}", flush=True)
        rc = subprocess.run([str(zo.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", str((FOLDS / f"plan_{rid}.json").relative_to(zo.ROOT))], cwd=zo.ROOT, env=env).returncode
        if rc:
            print(f"{rid}: run_folds rc {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(run() if "--run" in sys.argv else build())
