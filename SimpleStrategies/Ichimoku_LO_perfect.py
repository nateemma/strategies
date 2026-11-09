"""Ichimoku_LO with a PERFECT leak oracle (feature 043): the census and control arm. LOOKAHEAD by
design; refuses to run outside backtest. Committed (unlike the generated sweep arms)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from Ichimoku_LO import Ichimoku_LO  # noqa: E402


class Ichimoku_LO_perfect(Ichimoku_LO):
    LEAK_ORACLE = {"mode": "perfect"}
