"""057 model check: run directory, deterministic writers and the staleness stamp (data-model.md state transitions).

Tables are stale when any fold's model-key hash, the adapter version or the plan sha changes since they were
written; the repository commit is recorded but does not make tables stale (research.md R12)."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from research.model_check.core.spec import Refused


HERE = Path(__file__).resolve().parents[1]
RUNS = HERE / "runs"
STATES = ("planned", "predictions_written", "baselines_fitted", "scored", "judged")


def plan_sha(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, default=str).encode()).hexdigest()[:16]


def repo_commit(cwd: Path = HERE) -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def _clean(o):
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else round(o, 8)
    if isinstance(o, (np.floating,)):
        return _clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return o


def dumps(doc: dict) -> str:
    """Deterministic JSON (sorted keys, fixed float rounding, NaN -> null): byte-identical reruns (SC-003)."""
    return json.dumps(_clean(doc), indent=1, sort_keys=True, ensure_ascii=False) + "\n"


class Run:
    def __init__(self, model_id: str, root: Path = RUNS):
        self.dir = root / model_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stamp_path = self.dir / "stamp.json"

    def path(self, *parts: str) -> Path:
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def write_json(self, name: str, doc: dict) -> Path:
        p = self.path(name)
        p.write_text(dumps(doc))
        return p

    def write_table(self, name: str, df: pd.DataFrame) -> Path:
        p = self.path(name)
        df = df.reindex(columns=sorted(df.columns, key=lambda c: (c not in ("date", "pair", "fold_key"), c)))
        df.sort_values([c for c in ("fold_key", "date", "pair") if c in df.columns]).reset_index(drop=True) \
            .to_parquet(p, index=False)
        return p

    def read_table(self, name: str) -> pd.DataFrame:
        p = self.path(name)
        if not p.exists():
            raise Refused(f"{p} missing: run the earlier step first")
        return pd.read_parquet(p)

    def stamp(self) -> dict:
        return json.loads(self.stamp_path.read_text()) if self.stamp_path.exists() else {"state": "planned"}

    def advance(self, state: str, identity: dict) -> None:
        cur = self.stamp()
        doc = {**cur, "state": state, "identity": identity, "commit": repo_commit()}
        self.stamp_path.write_text(dumps(doc))

    def require(self, state: str, identity: dict) -> None:
        cur = self.stamp()
        if STATES.index(cur.get("state", "planned")) < STATES.index(state):
            raise Refused(f"{self.dir.name}: state {cur.get('state')!r}, need {state!r}")
        if cur.get("identity") != _clean(identity):
            raise Refused(f"{self.dir.name}: stored tables are stale (model keys / adapter version / plan changed): "
                          f"re-run predict")
