"""062: the weight-sizer arm classes and fold plans (preregistration.json). Runs nothing.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.xsel.build

Needs results/weights_<arm>.feather (research.xsel.weights; sha256 in results/tables.json, checked here).
Writes NNNC/NNNC_XS_*.py (+ .json copied from NNNC_W_FREE's) and evaluation/folds/plan_<run id>.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
OUT = HERE / "results"
HEAD = "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
DOC = "(feature 062, research/xsel/build.py; GENERATED, preregistration.json)"
BASE = "NNNC_W_FREE"
SRC_PLAN = "plan_w_free_b150w.json"
ALL = tuple(f"f{i:02d}" for i in range(15))
PLACEBOS = tuple(f"xsp{k:02d}" for k in range(1, 11))


def runs() -> dict:
    """run id -> (class, folds, doc, weight table or '')"""
    out = {"xs_neutral": ("NNNC_XS_NEUTRAL", ("f00", "f08"), "instrument arm: every weight 1; must equal w_free", ""),
           "xs_bar": ("NNNC_XS_BAR", ALL, "dir_mkt_h8 same-bar selector (raw8_xa scores)", "weights_xs_bar"),
           "xs_size": ("NNNC_XS_SIZE", ALL, "dir_mkt_h8 threshold sizer (raw8_xa scores)", "weights_xs_size")}
    for k, rid in enumerate(PLACEBOS, 1):
        out[rid] = (f"NNNC_XS_PL{k:02d}", ALL, f"placebo same-bar selector: hash rank, seed {620 + k}", f"weights_{rid}")
    return out


def check_tables() -> None:
    want = json.loads((OUT / "tables.json").read_text())
    for name, h in want.items():
        if hashlib.sha256((OUT / name).read_bytes()).hexdigest() != h:
            raise SystemExit(f"REFUSED: {name} differs from results/tables.json")


def main() -> int:
    check_tables()
    bj = json.loads((STRAT / "NNNC" / f"{BASE}.json").read_text())
    sp = json.loads((STRAT / "evaluation" / "folds" / SRC_PLAN).read_text())
    for rid, (cls, folds, doc, table) in runs().items():
        body = f'    WEIGHT_TABLE = "research/xsel/results/{table}.feather"\n' if table else '    WEIGHT_TABLE = ""\n'
        (STRAT / "NNNC" / f"{cls}.py").write_text(
            f'{HEAD}"""{doc} {DOC}."""\n\nimport sys\nfrom pathlib import Path\n\n'
            "sys.path.append(str(Path(__file__).parent))\n\n"
            f"from _weight_sizer import WeightSizerMixin  # noqa: E402\nfrom {BASE} import {BASE}  # noqa: E402\n\n\n"
            f"class {cls}(WeightSizerMixin, {BASE}):\n{body}")
        (STRAT / "NNNC" / f"{cls}.json").write_text(json.dumps(dict(bj, strategy_name=cls), indent=4) + "\n")
        p = {k: v for k, v in sp.items() if k not in ("folds", "note", "derived_from")}
        p.update(run_id=rid, base_strategy=cls, derived_from=SRC_PLAN,
                 note=f"062 dir_mkt selector arm {rid} (research/xsel/preregistration.json)")
        p["folds"] = [dict(f, strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{rid}_{f['fold_id']}",
                           status="planned") for f in sp["folds"] if f["fold_id"] in folds]
        if "thresholds" in sp:
            p["thresholds"] = {k: v for k, v in sp["thresholds"].items() if k in folds}
        if len(p["folds"]) != len(folds):
            raise SystemExit(f"REFUSED: {rid}: {len(p['folds'])} folds, expected {len(folds)}")
        (STRAT / "evaluation" / "folds" / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
        print(f"   {rid}: {cls}, {len(p['folds'])} folds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
