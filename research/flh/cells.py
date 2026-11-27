"""058 cells and matrices: canonical definition, hash, run-directory layout, completeness, matrix expansion
(contracts/cell.md)."""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

HARNESS_VERSION = "1"
HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
PREREG = HERE / "preregistration.json"
FOLD_PLAN = HERE.parents[1] / "evaluation" / "folds" / "plan_cs_tba.json"


@dataclass
class Cell:
    label: str
    inputs: str
    window: int
    arch: str
    size: str = "m"
    recipe: str = "production"
    seed: int = 1
    folds: str = "screen"                  # "screen" | "all" | "f02,f04"
    mode: str = "harness"                  # "harness" | "production"
    label_params: dict = field(default_factory=dict)

    def canonical(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    def hash(self) -> str:
        from research.flh.inputs import inputs_dir, labels_dir

        from research.flh.recipe import get as get_recipe

        ld, idr = labels_dir(self.label).name, inputs_dir(self.inputs)[0].name
        try:                                      # the recipe's CONTENT, not just its name, keys the cell
            rc = json.dumps(get_recipe(self.recipe).as_dict(), sort_keys=True)
        except KeyError:
            rc = self.recipe
        h = hashlib.sha256((self.canonical() + ld + idr + rc + HARNESS_VERSION).encode())
        return h.hexdigest()[:12]

    def fold_ids(self) -> list[str]:
        pre = json.loads(PREREG.read_text())
        if self.folds == "screen":
            return list(pre["screen_folds"])
        if self.folds == "all":
            return [f for f, e in pre["default_eras"].items() if e in ("early", "late")]
        return [f.strip() for f in self.folds.split(",") if f.strip()]


def run_dir(h: str) -> Path:
    return RUNS / h


def fold_plan(fold_ids: list[str]) -> list[dict]:
    p = json.loads(FOLD_PLAN.read_text())
    return [{k: f[k] for k in ("fold_id", "train_start", "train_end", "test_start", "test_end")}
            for f in p["folds"] if f["fold_id"] in fold_ids]


def is_trained(h: str, fold_ids: list[str]) -> bool:
    s = run_dir(h) / "summary.json"
    if not s.exists():
        return False
    done = json.loads(s.read_text()).get("folds", {})
    return all(f in done and done[f].get("status") == "ok" for f in fold_ids)


def is_complete(h: str, fold_ids: list[str], matrix: str) -> bool:
    from research.model_check.core.store import RUNS as MC_RUNS

    return is_trained(h, fold_ids) and (MC_RUNS / f"flh__{h}__{matrix}" / "report.json").exists()


@dataclass
class Matrix:
    name: str
    cells: list[Cell]


def load_matrix(path: str | Path) -> Matrix:
    m = json.loads(Path(path).read_text())
    ex = m.get("exclude", []) + m.get("paused", []) + m.get("gated", [])
    # "paused": held back (run order only); "gated": held back until a pre-registered check opens them. Hashes unchanged.
    cells = []
    for lab, inp, arc, seed in itertools.product(m["labels"], m["inputs"], m["archs"], m.get("seeds", [1])):
        for w in inp["windows"]:
            for size in arc.get("sizes", ["m"]):
                c = Cell(label=lab["name"], label_params=lab.get("params", {}), inputs=inp["name"], window=int(w),
                         arch=arc["name"], size=size, recipe=m.get("recipe", "production"), seed=int(seed),
                         folds=m.get("folds", "screen"), mode=m.get("mode", "harness"))
                d = asdict(c)
                if any(all(d.get(k) == v for k, v in e.items()) for e in ex):
                    continue
                cells.append(c)
    if m.get("order") == "window_first":         # run order only (hashes unchanged): short windows first, stable
        cells.sort(key=lambda c: c.window)
    first = m.get("priority_labels", [])         # run order only: these labels' cells first (stable within)
    if first:
        cells.sort(key=lambda c: first.index(c.label) if c.label in first else len(first))
    return Matrix(m["name"], cells)
