"""Run the existing evaluators on sandbox records (feature 042, contract C5, research R3).

Their logic is not edited: `judge.STRAT`, `pool.ARMS` and `bootstrap.BT_RESULTS` are the only path bindings, and this
points them at a sandbox root and always restores them.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

from evaluation import bootstrap, pool
from research.nnnc_switches import judge


@contextlib.contextmanager
def sandbox_root(run_root: Path):
    root = Path(run_root)
    saved = (judge.STRAT, pool.ARMS, bootstrap.BT_RESULTS)
    judge.STRAT, pool.ARMS, bootstrap.BT_RESULTS = root, root / "regime" / "arms", root / "backtest_results"
    try:
        yield
    finally:
        judge.STRAT, pool.ARMS, bootstrap.BT_RESULTS = saved
