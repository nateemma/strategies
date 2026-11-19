"""057 model check: refuse heavy work while another heavy job runs (one trainer / backtest at a time), and refuse to
predict unless the pre-registration is committed and clean (the 056 pattern)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from research.model_check.core.spec import Refused


HEAVY = (r"freqtrade (backtesting|lookahead-analysis|hyperopt)|run_folds\.py|research\.model_check (predict|all)"
         r"|research\.flh (cell|repro|diagnose|matrix)")      # 058 harness training


def busy() -> list[str]:
    r = subprocess.run(["pgrep", "-fl", HEAVY], capture_output=True, text=True)
    me = {str(os.getpid()), str(os.getppid())}
    return [ln for ln in r.stdout.splitlines() if ln.strip() and ln.split()[0] not in me]


def committed_and_clean(path: Path) -> bool:
    cwd = path.parent
    logged = subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(path)], cwd=cwd, capture_output=True,
                            text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(path)], cwd=cwd, capture_output=True,
                           text=True).stdout.strip()
    return bool(logged) and not dirty


def require_heavy_ok(prereg: Path) -> None:
    bad = []
    if not committed_and_clean(prereg):
        bad.append(f"{prereg.name} is not committed and clean")
    b = busy()
    if b:
        bad.append(f"another heavy job is running: {b}")
    if bad:
        raise Refused("; ".join(bad))
