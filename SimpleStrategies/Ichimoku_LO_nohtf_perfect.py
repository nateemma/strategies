"""Ichimoku_LO_nohtf with the PERFECT leak oracle: the census/control arm of the "nohtf" variant
(feature 043). LOOKAHEAD by design; refuses to run outside backtest."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from Ichimoku_LO_nohtf import Ichimoku_LO_nohtf  # noqa: E402


class Ichimoku_LO_nohtf_perfect(Ichimoku_LO_nohtf):
    LEAK_ORACLE = {"mode": "perfect"}
