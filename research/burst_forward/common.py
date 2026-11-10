"""048 blind forward check of the 046 burst sizer: window, arms, paths, refusals."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.leak_oracle import common as LC  # noqa: E402

FOLDS_DIR = STRAT / "evaluation" / "folds"
ARMS_DIR = STRAT / "regime" / "arms"
DATA = ROOT / "user_data" / "data" / "binanceus"
PREREG = HERE / "preregistration.json"
INSTRUMENT = HERE / "instrument.json"
READING = HERE / "reading.json"
REPORT = HERE / "report.md"

TEST_START, TEST_END = "2026-09-07", "2026-11-10"
TIMERANGE = "20260907-20261110"
CONFIG = "user_data/strategies/config/config_wf_b150w.json"
SRC_FOLD = "f14"
FOLD = "fwd1"
#: forward run id -> (the 046 b150w plan whose f14 it freezes, base class); the neutral plan has no f14, so it
#: takes the sizer plan's f14 with the neutral class
ARMS = {"fwd_neutral_b150w": ("bs_free_b150w", "NNNC_BS_FREE_NEUTRAL"),
        "fwd_width_b150w": ("w_free_b150w", "NNNC_W_FREE"),
        "fwd_sizer_b150w": ("bs_free_b150w", "NNNC_BS_FREE"),
        "fwd_placebo_b150w": ("bs_placebo_b150w", "NNNC_BS_FREE_PLACEBO")}
ORDER = tuple(ARMS)
SEED = 48
N_BOOT = 10_000
MIN_BURST = 5
BAR_MIN = 15
PAIRS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")

write_json, _git = LC.write_json, LC._git


def plan(run_id: str) -> dict:
    return json.loads((FOLDS_DIR / f"plan_{run_id}.json").read_text())


def record_paths(run_id: str) -> list[Path]:
    return [ARMS_DIR / f"{f['arm_tag']}_{f['fold_id'].upper()}.json" for f in plan(run_id)["folds"]]


def refusals(run_ids=(), need_env: bool = False) -> list[str]:
    """Pre-registration committed and clean; existing records newer than it; for runs: JWT env, no other job."""
    paths = [q for r in run_ids for q in record_paths(r) if q.is_file()]
    bad = LC.refusals(paths, PREREG)
    if need_env:
        from research.burst_sizer.run import busy

        if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
            bad.append("FREQTRADE__API_SERVER__JWT_SECRET_KEY is unset: run under `zsh -ic`")
        if busy():
            bad.append(f"another heavy job is running: {busy()}")
    return bad
