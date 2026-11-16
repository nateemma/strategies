"""056i: run the arms' fold backtests one process at a time (neutral first, then judge.py instrument).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.atr_sizer.run [--arm RUN_ID ...]

Refuses unless the pre-registration is committed and clean, the JWT env is set (run under `zsh -ic`), and no
other freqtrade backtest is running. Never touches the live bots: it only starts run_folds subprocesses.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from research.atr_sizer.build import HERE, RUNS, RUNS_B150, RUNS_F150, RUNS_R150, RUNS_BRK, RUNS_W150
from research.burst_sizer.run import busy
from research.zlema_oracle import zo
from research.zlema_target.build import FOLDS

ROOT = zo.ROOT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", choices=list(RUNS) + list(RUNS_B150) + list(RUNS_F150) + list(RUNS_R150) + list(RUNS_BRK) + list(RUNS_W150))
    ap.add_argument("--bwf", action="store_true", help="056o: run every RUNS_W150 arm (preregistration_bwf.json)")
    ap.add_argument("--brk", action="store_true", help="056n: run the breakout_gbb arms (preregistration_brk.json)")
    ap.add_argument("--rtilt", action="store_true", help="056l: run every RUNS_R150 arm (preregistration_rtilt.json)")
    ap.add_argument("--filter", action="store_true", help="056k: run every RUNS_F150 arm (preregistration_filter.json)")
    ap.add_argument("--b150", action="store_true", help="056j: run every RUNS_B150 arm (preregistration_b150.json)")
    a = ap.parse_args(argv)
    pre = HERE / ("preregistration_bwf.json" if a.bwf or any(x in RUNS_W150 for x in a.arm or []) else
                  "preregistration_brk.json" if a.brk or any(x in RUNS_BRK for x in a.arm or []) else
                  "preregistration_rtilt.json" if a.rtilt or any(x in RUNS_R150 for x in a.arm or []) else
                  "preregistration_filter.json" if a.filter or any(x in RUNS_F150 for x in a.arm or []) else
                  "preregistration_b150.json" if a.b150 or any(x in RUNS_B150 for x in a.arm or []) else
                  "preregistration.json")
    bad = []
    if not subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(pre)], cwd=zo.STRAT, capture_output=True,
                          text=True).stdout.strip() or subprocess.run(
            ["git", "status", "--porcelain", "--", str(pre)], cwd=zo.STRAT, capture_output=True, text=True).stdout.strip():
        bad.append("preregistration.json is not committed and clean")
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        bad.append("FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: run under `zsh -ic` (~/.freqtrade_env)")
    if busy():
        bad.append(f"another heavy job is running: {busy()}")
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    env = {**os.environ, "PYTHONPATH": "user_data/strategies", "FT_MODEL_EVAL_STRICT": "1"}
    for rid in a.arm or (list(RUNS_W150) if a.bwf else list(RUNS_BRK) if a.brk else list(RUNS_R150) if a.rtilt else list(RUNS_F150) if a.filter else list(RUNS_B150) if a.b150 else list(RUNS)):
        print(f"== {rid}", flush=True)
        rc = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", str((FOLDS / f"plan_{rid}.json").relative_to(ROOT))], cwd=ROOT, env=env).returncode
        if rc:
            print(f"{rid}: run_folds rc {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
