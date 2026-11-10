"""048: run the four forward arms, one run_folds process at a time (neutral first). Under `zsh -ic`."""
from __future__ import annotations

import os
import subprocess
import sys

from research.burst_forward import common as C


def main() -> int:
    bad = C.refusals(need_env=True)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    env = {**os.environ, "PYTHONPATH": "user_data/strategies"}
    for run_id in C.ORDER:
        print(f"== {run_id}", flush=True)
        rc = subprocess.run([str(C.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", f"user_data/strategies/evaluation/folds/plan_{run_id}.json"],
                            cwd=C.ROOT, env=env).returncode
        if rc:
            print(f"{run_id}: run_folds rc {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
