"""043 degraded-oracle sweep: shared paths, eras, costs and the pre-registration gate."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
ROOT = STRAT.parents[1]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(STRAT), str(STRAT / "evaluation"), str(STRAT / "utils")) if p not in sys.path]

SINK = ROOT / "user_data" / "data" / "leak_oracle"
DATADIR = ROOT / "user_data" / "data" / "binanceus"
CONFIG = STRAT / "config" / "config_wf.json"
SRC_PLAN = STRAT / "evaluation" / "folds" / "plan_st_g24_rev_pw.json"
# Study variant (env LO_VARIANT). "" = the pre-registered study on Ichimoku as shipped. "nohtf" =
# exploratory follow-up with Ichimoku's 1 h trend filter off (preregistration_nohtf.json); it gets its own
# classes, plans, results, sweep log and replay file, and reuses the base calibration.
VARIANTS = {"": "Ichimoku_LO", "nohtf": "Ichimoku_LO_nohtf"}
VARIANT = os.environ.get("LO_VARIANT", "")
if VARIANT not in VARIANTS:
    raise SystemExit(f"unknown LO_VARIANT {VARIANT!r} (known: {sorted(VARIANTS)})")
SFX = f"_{VARIANT}" if VARIANT else ""
BASE_CLASS = VARIANTS[VARIANT]
VARIANT_PREREG = HERE / f"preregistration{SFX}.json" if VARIANT else None
PLANS = HERE / f"plans{SFX}"
RESULTS = HERE / f"results{SFX}"
PREREG = HERE / "preregistration.json"
CALIBRATION = HERE / "calibration.json"
INSTRUMENT = HERE / "instrument.json"
CAUSALITY = HERE / "causality.json"
REPLAY_FILE = SINK / f"replay_logistic{SFX}.feather"

E0 = ("20220101", "20230101")
CENSUS_RANGE = "20210301-20260907"
CENSUS_CLASS = f"{BASE_CLASS}_perfect"
EARLY = tuple(f"f{i:02d}" for i in range(8))
LATE = tuple(f"f{i:02d}" for i in range(8, 15))
ERAS = ("E0", "early", "late")
FEE = 0.0010
SLIPPAGE_BPS = (5.0, 15.0)
VERDICT_BPS = 5.0
HORIZON = 26
BARS_PER_DAY = 96


def era_of(window: str) -> str:
    if window == "e0":
        return "E0"
    return "early" if window in EARLY else "late" if window in LATE else ""


def windows() -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """{window_id: (test_start, test_end)} for e0 and the 15 folds (UTC, end exclusive)."""
    plan = json.loads(SRC_PLAN.read_text())
    out = {"e0": (pd.Timestamp(E0[0], tz="UTC"), pd.Timestamp(E0[1], tz="UTC"))}
    for f in plan["folds"]:
        a, b = f["test_timerange"].split("-")
        out[f["fold_id"]] = (pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"))
    return out


def _git(*args) -> str:
    return subprocess.check_output(["git", "-C", str(STRAT), *args], text=True).strip()


def refusals(result_paths=(), prereg: Path | None = None) -> list[str]:
    """Why results may not be read yet (FR-011): the pre-registration must be tracked, clean, and
    committed before every named result file was written."""
    prereg = prereg or PREREG
    if not prereg.exists():
        return [f"{prereg} missing"]
    rel = str(prereg.relative_to(STRAT))
    if not _git("ls-files", "--", rel):
        return [f"{rel} is not committed"]
    if _git("status", "--porcelain", "--", rel):
        return [f"{rel} has uncommitted changes"]
    ts = float(_git("log", "-1", "--format=%ct", "--", rel) or 0)
    return [f"{p} is older than the pre-registration commit" for p in result_paths
            if Path(p).exists() and os.path.getmtime(p) < ts]


def refuse_unless_registered(result_paths=(), prereg: Path | None = None) -> int | None:
    bad = refusals(result_paths, prereg)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    return None


def prereg() -> dict:
    return json.loads(PREREG.read_text())


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(path)


def update_json(path: Path, key: str, value) -> None:
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = value
    write_json(path, d)


def slippage_cost(stake: float, bps: float) -> float:
    """Slippage on a round trip, on top of the backtest's own fee: stake x 2 x s."""
    return stake * 2 * bps / 1e4
