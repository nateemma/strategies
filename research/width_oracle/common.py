"""044 width-expansion oracle: shared paths, windows, eras and the pre-registration gate.

Generic helpers (refusals, write_json, slippage) come from research.leak_oracle.common, pointed at this
study's pre-registration.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from research.leak_oracle import common as LC

STRAT, ROOT = LC.STRAT, LC.ROOT
HERE = Path(__file__).resolve().parent
NNNC = STRAT / "NNNC"
FOLDS = STRAT / "evaluation" / "folds"
ARMS_DIR = STRAT / "regime" / "arms"
SINK = LC.SINK
PLANS = HERE / "plans"
RESULTS = HERE / "results"
PREREG = HERE / "preregistration.json"
INSTRUMENT = HERE / "instrument.json"
K_FILE = RESULTS / "k.json"
CALIBRATION = RESULTS / "calibration.json"
REPLAY_FILE = SINK / "replay_width.feather"

WF_PLAN = FOLDS / "plan_w_free.json"            # 15 walk-forward folds of the width book
E0_PLAN = FOLDS / "plan_y22cs_aro_rv.json"      # the four 2022 quarters on the Y22 ARO weights
WF_BASE, E0_BASE = "NNNC_W_FREE_WX", "NNNC_W_FREE_Y22_WX"
WF_REF, E0_REF = "w_free", "y22cs_aro_rv"       # reference run ids (byte identity, model keys)
SIGNAL, HORIZON = "bb_width_expansion_24", 24
EARLY = tuple(f"f{i:02d}" for i in range(8))
LATE = tuple(f"f{i:02d}" for i in range(8, 15))
ERAS = ("E0", "early", "late")
FEE, SLIPPAGE_BPS, VERDICT_BPS = LC.FEE, LC.SLIPPAGE_BPS, LC.VERDICT_BPS
MIN_CANDIDATES = 300
BARS_PER_DAY = 96

write_json, slippage_cost, _git = LC.write_json, LC.slippage_cost, LC._git


def window_id(fold_id: str, e0: bool) -> str:
    return f"y22_{fold_id}" if e0 else fold_id


def era_of(window: str) -> str:
    if window.startswith("y22_"):
        return "E0"
    return "early" if window in EARLY else "late" if window in LATE else ""


def _plan(p: Path) -> dict:
    return json.loads(p.read_text())


def windows() -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """{window_id: (test_start, test_end)}, UTC, end exclusive."""
    out = {}
    for p, e0 in ((E0_PLAN, True), (WF_PLAN, False)):
        for f in _plan(p)["folds"]:
            a, b = f["test_timerange"].split("-")
            out[window_id(f["fold_id"], e0)] = (pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"))
    return out


def refusals(result_paths=()) -> list[str]:
    return LC.refusals(result_paths, prereg=PREREG)


def refuse_unless_registered(result_paths=()) -> int | None:
    return LC.refuse_unless_registered(result_paths, prereg=PREREG)


def prereg() -> dict:
    return json.loads(PREREG.read_text())


def k_value() -> float:
    if not K_FILE.exists():
        raise SystemExit(f"REFUSED: {K_FILE} missing (run the census arm, then research.width_oracle.census)")
    return float(json.loads(K_FILE.read_text())["k"])
