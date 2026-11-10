"""052 bear fixes (A profit lock, B cascade cap) on the w_free width book: paths, arms, refusals."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

STRAT = Path(__file__).resolve().parents[2]
ROOT = STRAT.parents[1]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.leak_oracle import common as LC  # noqa: E402

FOLDS_DIR = STRAT / "evaluation" / "folds"
ARMS_DIR = STRAT / "regime" / "arms"
PREREG = HERE / "preregistration.json"
INSTRUMENT = HERE / "instrument.json"
VERDICT = HERE / "verdict.json"
FOLDS = tuple(f"f{i:02d}" for i in range(15))
E0_FOLDS = ("f00", "f01", "f02", "f03")
WF_SRC, E0_SRC = "plan_w_free.json", "plan_w_free_y22.json"

LOCK = "    PROFIT_LOCK_TRIGGER = 0.01\n    PROFIT_LOCK_LEVEL = 0.0025\n"
CAP = "    CASCADE_MIN_UNDERWATER = 3\n    CASCADE_UNDERWATER = -0.03\n"
#: run id -> (class, base class, body, source plan, folds); controls w_free / w_free_y22 are recorded, never run here
ARMS = {
    "bf_neutral": ("NNNC_BF_NEUTRAL", "NNNC_W_FREE", "", WF_SRC, ("f00", "f08")),
    "bf_neutral_y22": ("NNNC_BF_NEUTRAL_Y22", "NNNC_W_FREE_Y22", "", E0_SRC, ("f00",)),
    "bf_lock": ("NNNC_BF_LOCK", "NNNC_W_FREE", LOCK, WF_SRC, FOLDS),
    "bf_lock_y22": ("NNNC_BF_LOCK_Y22", "NNNC_W_FREE_Y22", LOCK, E0_SRC, E0_FOLDS),
    "bf_cap": ("NNNC_BF_CAP", "NNNC_W_FREE", CAP, WF_SRC, FOLDS),
    "bf_cap_y22": ("NNNC_BF_CAP_Y22", "NNNC_W_FREE_Y22", CAP, E0_SRC, E0_FOLDS),
}
ORDER = ("bf_neutral", "bf_neutral_y22", "bf_lock", "bf_lock_y22", "bf_cap", "bf_cap_y22")

write_json, _git = LC.write_json, LC._git


def plan(run_id: str) -> dict:
    return json.loads((FOLDS_DIR / f"plan_{run_id}.json").read_text())


def busy() -> list[str]:
    r = subprocess.run(["pgrep", "-fl", "freqtrade (backtesting|lookahead-analysis|hyperopt)"],
                       capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if ln.strip()]


def refusals(result_paths=()) -> list[str]:
    return LC.refusals(result_paths, prereg=PREREG)
