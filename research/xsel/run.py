"""062: run the selector arms' fold backtests, one process at a time (xs_neutral first; a mismatch stops the run).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xsel.run --user-approved [--arm A ...]

Refuses unless the pre-registration is committed and clean, --user-approved is given (the NNNC suspension is
lifted for 062 only, preregistration.json), the jwt secret is in the environment, and no other heavy job runs.
Never touches the live bots (pids 2661, 41849): it only starts its own run_folds subprocesses.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from research.model_check.core.busy import busy, committed_and_clean
from research.xsel.build import HERE, STRAT, runs

ORDER = ("xs_neutral", "xs_bar", "xs_size", *[f"xsp{k:02d}" for k in range(1, 11)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", choices=ORDER)
    ap.add_argument("--user-approved", action="store_true")
    a = ap.parse_args(argv)
    bad = []
    if not committed_and_clean(HERE / "preregistration.json"):
        bad.append("preregistration.json is not committed and clean")
    if not a.user_approved:
        bad.append("--user-approved not given (NNNC suspension)")
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        bad.append("FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: source ~/.freqtrade_env")
    if busy():
        bad.append(f"another heavy job is running: {busy()}")
    if set(ORDER) != set(runs()):
        bad.append("ORDER and build.runs() disagree")
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    root = STRAT.parents[1]
    env = {**os.environ, "PYTHONPATH": "user_data/strategies"}
    for arm in a.arm or ORDER:
        plan = STRAT / "evaluation" / "folds" / f"plan_{arm}.json"
        print(f"== {arm}", flush=True)
        rc = subprocess.run([str(root / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", str(plan.relative_to(root))], cwd=root, env=env).returncode
        if rc:
            print(f"{arm}: run_folds rc {rc}; stopping")
            return rc
        if arm == "xs_neutral":
            from research.xsel.judge import neutral_equal

            if not neutral_equal():
                print("REFUSED: xs_neutral differs from w_free_b150w; stopping before any selector arm")
                return 1
            print("   xs_neutral equals w_free_b150w on f00, f08", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
