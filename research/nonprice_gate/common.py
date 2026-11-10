"""051 non-price regime gate: paths, eras, constants, refusals.

Eras are 045's (E0 = 2022, early, late) on 045's width-book trade table. B25 is the 2025-10-06 .. 2026-07-01
BTC -54% drawdown inside `late`, where the book was profitable: the false-alarm window (a gate must not cut it).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from research.crossing_voi.common import busy
from research.indicator_voi import common as VC
from research.leak_oracle import common as LC

STRAT = LC.STRAT
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PREREG = HERE / "preregistration.json"
EXTERNAL = STRAT.parent / "data" / "external"
DAILY = EXTERNAL / "daily_051"
MANIFEST_051 = EXTERNAL / "manifest_051.json"
REGIME = RESULTS / "regime.feather"
TRADES = VC.RESULTS / "trades.feather"

ALTS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")
MAJORS = ("BTC", "ETH")
ERAS = VC.ERAS
B25 = (pd.Timestamp("2025-10-06", tz="UTC"), pd.Timestamp("2026-07-01", tz="UTC"))
GRID_START = pd.Timestamp("2021-01-01", tz="UTC")
GRID_END = pd.Timestamp("2026-09-08", tz="UTC")
SEED = 51
N_SHIFTS = 1000
write_json = LC.write_json


def refusals(result_paths=()) -> list[str]:
    bad = LC.refusals(result_paths, prereg=PREREG)
    if busy():
        bad.append(f"a freqtrade job is running (one heavy job at a time): {busy()}")
    return bad


def refuse() -> int | None:
    bad = refusals()
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    return None
