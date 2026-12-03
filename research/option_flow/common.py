"""076 option-flow screen: paths and constants (population and stats as 051 / 045)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from research.nonprice_gate import common as N

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PREREG = HERE / "preregistration.json"
RAW = N.EXTERNAL / "deribit_options" / "BTC"
BUCKETS = RESULTS / "buckets.feather"
REGIME = RESULTS / "regime.feather"
TRADES, write_json = N.TRADES, N.write_json
FIRST = pd.Timestamp("2024-11-21", tz="UTC")
POP = (pd.Timestamp("2024-12-01", tz="UTC"), pd.Timestamp("2026-09-08", tz="UTC"))
SPLIT = pd.Timestamp("2025-10-06", tz="UTC")
FEATURES = ("pcr", "put_buy", "skew")
SEED, N_SHIFTS = 76, 1000
