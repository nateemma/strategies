"""057 model check: fold plans, eras (declared in the pre-registration, never inferred) and the purged training span.

Timestamps follow freqtrade's timerange semantics, which training and backtests use: train rows are
train_start <= date <= train_end 00:00 UTC; test rows are test_start <= date < test_end 00:00 UTC. Baselines fit on
train rows dated before test_start - horizon bars (Constitution XI purge)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from research.model_check.core.spec import Refused


STRAT = Path(__file__).resolve().parents[3]
FOLDS_DIR = STRAT / "evaluation" / "folds"
ERAS = ("early", "late", "already_read", "blind", "excluded")
JUDGED = ("early", "late")


@dataclass(frozen=True)
class Fold:
    plan: str
    fold_id: str
    era: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    raw: dict

    @property
    def key(self) -> str:
        return f"{self.plan}/{self.fold_id}"

    def purge_cut(self, horizon: int, minutes: int = 15) -> pd.Timestamp:
        return self.test_start - pd.Timedelta(minutes=minutes * horizon)

    def train_mask(self, dates: pd.Series, horizon: int, minutes: int = 15) -> pd.Series:
        return (dates >= self.train_start) & (dates <= self.train_end) & (dates < self.purge_cut(horizon, minutes))

    def test_mask(self, dates: pd.Series) -> pd.Series:
        return (dates >= self.test_start) & (dates < self.test_end)


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def load_plan(name: str, folds_dir: Path | None = None) -> dict:
    """`name` is a plan in this repo's evaluation/folds (validated by its fold-plan rules) or a path to a plan JSON
    (an outside user's own walk-forward plan: folds with fold_id, train_start/end, test_start/end)."""
    if name.endswith(".json") and Path(name).exists():
        plan = json.loads(Path(name).read_text())
        plan.setdefault("run_id", Path(name).stem)
        return plan
    p = (folds_dir or FOLDS_DIR) / f"plan_{name}.json"
    if not p.exists():
        raise Refused(f"plan {p} not found")
    plan = json.loads(p.read_text())
    try:
        import sys
        sys.path.insert(0, str(STRAT / "evaluation"))
        from foldplan import validate_plan

        err = validate_plan(plan)
    except ImportError:                          # outside this repo (the guide's example): no repo validator
        err = []
    if err:
        raise Refused(f"plan {name} invalid: {err}")
    plan.setdefault("run_id", name)
    return plan


def folds_for(plans: list[dict], eras: dict[str, str]) -> list[Fold]:
    """eras: {'<plan>/<fold_id>': era}; for the first (main) plan the key may be the bare fold_id."""
    main = plans[0]["run_id"]
    out, missing = [], []
    for plan in plans:
        for f in plan["folds"]:
            k = f"{plan['run_id']}/{f['fold_id']}"
            era = eras.get(k) or (eras.get(f["fold_id"]) if plan["run_id"] == main else None)
            if era is None:
                missing.append(k)
                continue
            if era not in ERAS:
                raise Refused(f"{k}: era {era!r} not in {ERAS}")
            out.append(Fold(plan["run_id"], f["fold_id"], era, _ts(f["train_start"]), _ts(f["train_end"]),
                            _ts(f["test_start"]), _ts(f["test_end"]), f))
    if missing:
        raise Refused(f"folds with no declared era in the pre-registration: {missing}")
    return out
