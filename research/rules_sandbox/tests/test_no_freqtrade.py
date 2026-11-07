"""The replay path never imports freqtrade (042 FR-008): run in a process where importing it fails."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

STRAT = Path(__file__).resolve().parents[3]

SCRIPT = textwrap.dedent("""
    import sys
    sys.modules["freqtrade"] = None      # any `import freqtrade...` now raises ImportError
    sys.modules["mlx"] = None
    sys.path[:0] = ["{strat}", "{strat}/evaluation"]
    import json, numpy as np, pandas as pd
    from pathlib import Path
    from research.rules_sandbox import books, cache, records, replay, rules
    from research.rules_sandbox import evaluate, screen, verify
    from research.nnnc_switches import judge
    from research.exit_coupling import paths as P

    assert "freqtrade.configuration" not in sys.modules
    b = P.Bars(*(np.full(50, 100.0) for _ in range(4)), atr=np.full(50, 0.01), rvol=np.ones(50), gm=np.zeros(50))
    d = np.datetime64("2023-01-01", "ns") + np.arange(50) * np.timedelta64(15, "m")
    from utils.ExitPolicy import ExitParams
    pi = replay.PairInput(b, np.full(50, 1000.0), d, np.array([10]))
    r = replay.run({{"A/USDT": pi}}, ["A/USDT"], {{"A/USDT": 1}}, {{"A/USDT": 40}}, ExitParams(), None)
    assert len(r.trades) == 1
    print("OK")
""")


def test_replay_runs_with_freqtrade_blocked():
    out = subprocess.run([sys.executable, "-c", SCRIPT.format(strat=STRAT)], capture_output=True, text=True, cwd=STRAT)
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr[-1500:]
