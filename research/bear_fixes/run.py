"""052: run the arms' fold backtests, one process at a time. Run under `zsh -ic` (JWT env).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear_fixes.run [--arm A ...]

Refuses unless the pre-registration is committed and clean and no other freqtrade backtest runs. The user lifted the
NNNC suspension for A and B (2026-11-10). Never touches the live bots: it only starts its own run_folds subprocesses.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from research.bear_fixes import common as C


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", choices=C.ORDER)
    a = ap.parse_args(argv)
    bad = C.refusals()
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        bad.append("FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: run under `zsh -ic` (~/.freqtrade_env)")
    if C.busy():
        bad.append(f"another heavy job is running: {C.busy()}")
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    env = {**os.environ, "PYTHONPATH": "user_data/strategies"}
    for arm in a.arm or C.ORDER:
        print(f"== {arm}", flush=True)
        rc = subprocess.run([str(C.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", f"user_data/strategies/evaluation/folds/plan_{arm}.json"], cwd=C.ROOT, env=env).returncode
        if rc:
            print(f"{arm}: run_folds rc {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
