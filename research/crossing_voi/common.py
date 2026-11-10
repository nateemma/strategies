"""047 crossing-event value-of-information screen: paths, constants, eras/windows (045/044), gates."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from research.indicator_screen import harvest as H
from research.indicator_voi import common as VC
from research.leak_oracle import common as LC

STRAT = LC.STRAT
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PREREG = HERE / "preregistration.json"
TRADES = VC.RESULTS / "trades.feather"          # 045's table (read-only)
CACHE = H.CACHE

EVENTS = RESULTS / "events.feather"
EVENTS_META = RESULTS / "events.json"
EVENT_ROWS = RESULTS / "event_rows.npz"
INSTRUMENT = RESULTS / "instrument.json"
STAGE1 = RESULTS / "stage1.json"
STAGE0 = RESULTS / "stage0.json"
MECH = RESULTS / "mech_forecasts.feather"
STAGE2 = RESULTS / "stage2.json"
VERDICT = RESULTS / "verdict.json"

ERAS, CONFIRM, SELECT_ERA = VC.ERAS, VC.CONFIRM, VC.SELECT_ERA
windows = VC.windows
HORIZONS = (4, 16, 48, 96)
DIRS = ("up", "down")
SEED = 47
N_SHIFTS = 1000
P_STAGE1, P_STAGE2 = 99, 95
MIN_MATCHED = 0.90
BASE_RATE_BOUNDS = (0.10, 0.90)
MAX_TRAIN = 80_000
MAX_SURVIVORS = 40
BREAKEVEN_Q = tuple(round(0.025 * k, 3) for k in range(21))
BREAKEVEN_SEEDS = 200
ALIAS_AGREE = 0.99
NATIVE_AGREE = 0.999
SURVIVOR_GROUP = 0.95
RANDOM_SEED0 = 4700
CHANCE_SEEDS, CHANCE_SEED0, CHANCE_H = 200, 4900, 16
FLIP_SEED0 = 4800
TOP_N = 20
SLIP15 = 15e-4
BAR_MIN = 15

write_json = LC.write_json


def key(sid: str, d: str, h: int) -> str:
    return f"{sid}|{d}|{h}"


def busy() -> list[str]:
    r = subprocess.run(["pgrep", "-fl", "freqtrade (backtesting|lookahead-analysis|hyperopt)"],
                       capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if ln.strip()]


def refusals(result_paths=()) -> list[str]:
    bad = LC.refusals(result_paths, prereg=PREREG)
    if busy():
        bad.append(f"a freqtrade job is running (one heavy job at a time): {busy()}")
    return bad


def refuse(result_paths=()) -> int | None:
    bad = refusals(result_paths)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    return None


def read(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}
