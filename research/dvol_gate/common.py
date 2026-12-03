"""075 DVOL regime gate: paths and constants. Population, eras and rules are 051's (research/nonprice_gate)."""
from __future__ import annotations

from pathlib import Path

from research.nonprice_gate import common as N

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PREREG = HERE / "preregistration.json"
DVOL_DIR = N.EXTERNAL / "deribit_dvol"
MANIFEST = N.EXTERNAL / "manifest_075.json"
REGIME = RESULTS / "regime.feather"
BTC_1H = N.STRAT.parent / "data" / "binanceus" / "BTC_USDT-1h.feather"
RAW_COLS = ("dvol", "dvol7", "vrp")
TRADES, ERAS, B25, SEED, N_SHIFTS, write_json = N.TRADES, N.ERAS, N.B25, N.SEED, N.N_SHIFTS, N.write_json
