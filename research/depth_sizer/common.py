"""054 depth sizer backtest: paths, folds, arms, constants (preregistration.json)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

STRAT = Path(__file__).resolve().parents[2]
ROOT = STRAT.parents[1]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.burst_sizer import common as BC  # noqa: E402
from research.leak_oracle import common as LC  # noqa: E402

FOLDS_DIR, ARMS_DIR = BC.FOLDS_DIR, BC.ARMS_DIR
#: "" = the original registration; "t90" = amendment 2 (preregistration_t90.json: trailing 90-day shares)
VARIANT = __import__("os").environ.get("D3_VARIANT", "")
SFX = f"_{VARIANT}" if VARIANT else ""
PREREG = HERE / ("preregistration_t90.json" if VARIANT == "t90" else "preregistration.json")
SHARES = HERE / "shares.json"
SHARES_T90 = HERE / "results" / "shares_t90.feather"
INSTRUMENT = HERE / f"instrument{SFX}.json"
VERDICT = HERE / f"verdict{SFX}.json"


def R(rid: str) -> str:
    """Depth-arm run id under the active variant (controls are never suffixed)."""
    if not VARIANT or not rid.startswith("d3"):
        return rid
    head, tail = rid.rsplit("_b150w", 1)
    return f"{head}_{VARIANT}_b150w{tail}"
FEATURE = STRAT / "research" / "depth_gate" / "results" / "hist_depth.feather"
FOLDS, EARLY, LATE = BC.FOLDS, BC.EARLY, BC.LATE
CUT = "log(0.7)"
F00_SHARE = 0.25            # no earlier fold has depth (UM archive starts 2023-01-01)
PLACEBO_SEED = 54
SRC = "plan_w_free_b150w.json"

#: run id -> (class, folds). Controls w_free_b150w and bs_free_b150w are recorded (046) and not re-run here.
ARMS = {
    "d3_neutral": ("NNNC_D3_FREE_NEUTRAL", ("f00", "f08")),
    "d3_free": ("NNNC_D3_FREE", FOLDS),
    "d3_placebo": ("NNNC_D3_FREE_PLACEBO", FOLDS),
    "d3bs_free": ("NNNC_D3BS_FREE", FOLDS),
}
CONFIG = None                # set in preregistration.json; None = the source plan's config


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan(run_id: str) -> dict:
    return json.loads((FOLDS_DIR / f"plan_{run_id}.json").read_text())


def record_paths(run_id: str) -> list[Path]:
    return [ARMS_DIR / f"{f['arm_tag']}_{f['fold_id'].upper()}.json" for f in plan(run_id)["folds"]]


def refusals(run_ids=()) -> list[str]:
    paths = [q for r in run_ids for q in record_paths(r) if q.is_file()]
    return LC.refusals(paths, PREREG)


write_json, _git = LC.write_json, LC._git
