"""060: run the arms' fold backtests, one process at a time (wf_neutral first; a neutral mismatch stops the run).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.wfilter.run --user-approved [--arm A ...]

Refuses unless the pre-registration is committed and clean, --user-approved is given (the NNNC suspension is
lifted for 060 only, preregistration.json), the jwt secret is in the environment, and no other heavy job runs.
Never touches the live bots (pids 2661, 41849): it only starts its own run_folds subprocesses.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from research.model_check.core.busy import busy, committed_and_clean
from research.wfilter.build import runs
from research.wfilter.scores import HERE, STRAT

ORDER = ("wf_neutral", "wf_xa", "wf_har", *[f"wfp{k:02d}" for k in range(1, 11)])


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
        if arm == "wf_neutral":
            from research.wfilter.judge import CONTROL, _key, trades

            n, c = trades("wf_neutral"), trades(CONTROL)
            if not _key(n).equals(_key(c[c.fold_id.isin(sorted(set(n.fold_id)))])):
                print("REFUSED: wf_neutral differs from w_free_b150w; stopping before any filter arm")
                return 1
            print("   wf_neutral equals w_free_b150w on f00, f08", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
