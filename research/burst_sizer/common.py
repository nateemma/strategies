"""046 burst sizer: paths, folds, arms, constants, the registration and suspension gates."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

STRAT = Path(__file__).resolve().parents[2]
ROOT = STRAT.parents[1]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.leak_oracle import common as LC  # noqa: E402

FOLDS_DIR = STRAT / "evaluation" / "folds"
ARMS_DIR = STRAT / "regime" / "arms"
#: "" = the v1 registration (base stake 900); "b150" = the amendment (preregistration_b150.json, base 150)
VARIANT = os.environ.get("BS_VARIANT", "")
SUFFIX = f"_{VARIANT}" if VARIANT else ""
PREREG = HERE / f"preregistration{SUFFIX}.json"
SHARES = HERE / "shares.json"
INSTRUMENT = HERE / f"instrument{SUFFIX}.json"
VERDICT = HERE / f"verdict{SUFFIX}.json"
GATE = STRAT / "research" / "live_pnl" / "gate.json"
VOI_TRADES = STRAT / "research" / "indicator_voi" / "results" / "trades.feather"

FOLDS = tuple(f"f{i:02d}" for i in range(15))
EARLY, LATE = FOLDS[:8], FOLDS[8:]
E0_FOLDS = ("f00", "f01", "f02", "f03")
E0_KEY = "20230102-20260907"           # the Y22 weights' training range (all four 2022 quarters)
RATIO = 2.0
BURST_PERIOD = 14
PLACEBO_SEED = 46
E0_SHARE_FIXED = 0.25
BAR_MIN = 15

#: run id -> (class, source plan, folds); w_free is the recorded control and is never run here
ARMS = {
    "bs_neutral": ("NNNC_BS_FREE_NEUTRAL", "plan_w_free.json", ("f00", "f08")),
    "bs_free": ("NNNC_BS_FREE", "plan_w_free.json", FOLDS),
    "bs_placebo": ("NNNC_BS_FREE_PLACEBO", "plan_w_free.json", FOLDS),
    "w_free_y22": ("NNNC_W_FREE_Y22", "E0", E0_FOLDS),
    "bs_free_y22": ("NNNC_BS_FREE_Y22", "E0", E0_FOLDS),
    "bs_cs_free": ("NNNC_BS_CS_FREE", "plan_cs_free.json", FOLDS),
}
#: amendment variants: the same classes on another config; every run id gets SUFFIX and w_free is re-run
VARIANTS = {"b150": {"config": "user_data/strategies/config/config_wf_b150.json",
                     "runs": ("bs_neutral", "w_free", "bs_free", "bs_placebo", "w_free_y22", "bs_free_y22")},
            "b150w": {"config": "user_data/strategies/config/config_wf_b150w.json",
                      "runs": ("bs_neutral", "w_free", "bs_free", "bs_placebo", "w_free_y22", "bs_free_y22")}}
E0_SRC_PLAN = STRAT / "research" / "width_oracle" / "plans" / "plan_wx_off_e0.json"

write_json, _git = LC.write_json, LC._git


def R(run_id: str) -> str:
    """The run id under the active variant."""
    return run_id + SUFFIX


def plan(run_id: str) -> dict:
    return json.loads((FOLDS_DIR / f"plan_{run_id}.json").read_text())


def record_paths(run_id: str, folds=None) -> list[Path]:
    p = plan(run_id)
    return [ARMS_DIR / f"{f['arm_tag']}_{f['fold_id'].upper()}.json" for f in p["folds"]
            if folds is None or f["fold_id"] in folds]


def refusals(run_ids=()) -> list[str]:
    """The pre-registration is committed and clean, and every existing arm record is newer than it."""
    paths = [q for r in run_ids for q in record_paths(r) if q.is_file()]
    return LC.refusals(paths, PREREG)


def gate_open() -> bool:
    try:
        return bool(json.loads(GATE.read_text()).get("open"))
    except (OSError, ValueError):
        return False
