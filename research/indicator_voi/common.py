"""045 indicator value-of-information screen: shared paths, constants, eras and the pre-registration gate.

Eras and windows are 044's (research.width_oracle.common); the gate and write_json are 043's generic ones,
pointed at this study's pre-registration.
"""
from __future__ import annotations

import json
from pathlib import Path

from research.indicator_screen import harvest as H
from research.leak_oracle import common as LC
from research.width_oracle import common as WC

STRAT = LC.STRAT
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PREREG = HERE / "preregistration.json"
INSTRUMENT = RESULTS / "instrument.json"
CACHE = H.CACHE

HORIZON = 24
ERAS = WC.ERAS                      # ("E0", "early", "late")
CONFIRM = ("late", "E0")
SELECT_ERA = "early"
BPS = (5.0, 15.0)
SEED = 45
PLACEBO_SEED = 4500
N_SHIFTS = 1000
MAX_TRAIN = 80_000
MIN_MINORITY = 0.20
MIN_MATCHED = 0.90
TOP_N = 20
CONTROLS = ("ctl:fwd_ret", "ctl:placebo")

era_of, windows = WC.era_of, WC.windows
write_json = LC.write_json


def refusals(result_paths=()) -> list[str]:
    return LC.refusals(result_paths, prereg=PREREG)


def refuse_unless_registered(result_paths=()) -> int | None:
    return LC.refuse_unless_registered(result_paths, prereg=PREREG)


def read(name: str) -> dict:
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else {}
