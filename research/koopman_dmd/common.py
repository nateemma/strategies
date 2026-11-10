"""050 Koopman/DMD: paths and constants (049's conventions), gates."""
from __future__ import annotations

from pathlib import Path

from research.nonlinear_noisy import common as NC

STRAT = NC.STRAT
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SERIES = RESULTS / "series"
PREREG = HERE / "preregistration.json"
PARAMS = RESULTS / "params.json"
TRADES = NC.TRADES
ALTS, PAIRS = NC.ALTS, NC.PAIRS
FIT_END, FIT_MIN_DAYS = NC.FIT_END, NC.FIT_MIN_DAYS
WARMUP, GAP_FLAG_BARS, GAP_WARMUP = NC.WARMUP, NC.GAP_FLAG_BARS, NC.GAP_WARMUP
ERAS, CONFIRM = NC.ERAS, NC.CONFIRM
SEED = 50
N_SHIFTS = 1000
load, era_of_date, busy, write_json, read = NC.load, NC.era_of_date, NC.busy, NC.write_json, NC.read


def refusals(paths=()) -> list[str]:
    from research.leak_oracle import common as LC
    bad = LC.refusals(paths, prereg=PREREG)
    if busy():
        bad.append(f"a freqtrade job is running: {busy()}")
    return bad


def refuse(paths=()) -> int | None:
    bad = refusals(paths)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    return None
