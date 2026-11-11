"""054: run the arms' fold backtests one process at a time (neutral first). User-approved 2026-11-11.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.run [--arm RUN_ID ...]

Refuses unless the pre-registration is committed and clean, the JWT env is set (run under `zsh -ic`), and no
other freqtrade backtest is running. Never touches the live bots: it only starts run_folds subprocesses.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from research.burst_sizer.run import busy
from research.depth_sizer import common as C
from research.depth_sizer.instrument import RUNS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", choices=RUNS)
    a = ap.parse_args(argv)
    bad = C.refusals(RUNS)
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        bad.append("FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: run under `zsh -ic` (~/.freqtrade_env)")
    if busy():
        bad.append(f"another heavy job is running: {busy()}")
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    env = {**os.environ, "PYTHONPATH": "user_data/strategies"}
    for rid in a.arm or RUNS:
        plan = C.FOLDS_DIR / f"plan_{rid}.json"
        print(f"== {rid}", flush=True)
        rc = subprocess.run([str(C.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", str(plan.relative_to(C.ROOT))], cwd=C.ROOT, env=env).returncode
        if rc:
            print(f"{rid}: run_folds rc {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
