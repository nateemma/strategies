"""053 depth gate: paths and constants (historical Binance UM bookDepth 2023-01..2026-09; forward binance.us record)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from research.leak_oracle import common as LC
from research.nonprice_gate import common as NC

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
EXTERNAL = NC.EXTERNAL
BOOK = EXTERNAL / "um_bookdepth"
MANIFEST = EXTERNAL / "manifest_053.json"
LIVE = STRAT.parent / "data" / "live_nnnc" / "live1"
RESULTS = HERE / "results"
PREREG = HERE / "preregistration.json"
SYMS = tuple(f"{a}USDT" for a in NC.ALTS) + ("BTCUSDT",)
FIRST_DAY, LAST_DAY = date(2023, 1, 1), date(2026, 9, 7)
EXT_FIRST, EXT_LAST = date(2026, 9, 8), date(2026, 12, 12)   # overlap extension for the spot/perp depth ratio
LIVE_START = "2026-10-16T16:00:00+00:00"
SEED = 53
B25 = NC.B25
busy = NC.busy
write_json, _git = LC.write_json, LC._git
