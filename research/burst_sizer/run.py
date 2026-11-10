"""046 T009: run the arms' fold backtests, one process at a time (research.md R9).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_sizer.run [--arm A ...] [--user-approved]

Refuses unless the pre-registration is committed and clean, the 036 cost gate is open (or the user said go:
--user-approved), and no other freqtrade backtest is running. Default order: bs_neutral first, then the rest.
Never touches the live bots (pids 2661, 41849): it only starts its own run_folds subprocesses.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from research.burst_sizer import common as C

ORDER = C.VARIANTS[C.VARIANT]["runs"] if C.VARIANT else (
    "bs_neutral", "bs_free", "bs_placebo", "w_free_y22", "bs_free_y22", "bs_cs_free")


def busy() -> list[str]:
    r = subprocess.run(["pgrep", "-fl", "freqtrade (backtesting|lookahead-analysis|hyperopt)"],
                       capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if ln.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", choices=ORDER)
    ap.add_argument("--user-approved", action="store_true", help="the user explicitly lifted the NNNC suspension")
    a = ap.parse_args(argv)
    bad = C.refusals()
    if not C.gate_open() and not a.user_approved:
        bad.append("the 036 cost gate is closed (research/live_pnl/gate.json) and --user-approved was not given")
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):   # else every fold is a silent zero_trade
        bad.append("FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: run under `zsh -ic` (~/.freqtrade_env)")
    if busy():
        bad.append(f"another heavy job is running: {busy()}")
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    env = {**os.environ, "PYTHONPATH": "user_data/strategies"}
    for arm in a.arm or ORDER:
        plan = C.FOLDS_DIR / f"plan_{C.R(arm)}.json"
        print(f"== {C.R(arm)}", flush=True)
        rc = subprocess.run([str(C.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", str(plan.relative_to(C.ROOT))], cwd=C.ROOT, env=env).returncode
        if rc:
            print(f"{arm}: run_folds rc {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
