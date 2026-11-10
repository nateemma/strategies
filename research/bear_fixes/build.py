"""052: the arm classes (NNNC/NNNC_BF_*.py + .json) and plans; model keys and width cuts asserted. Runs nothing.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear_fixes.build
"""
from __future__ import annotations

import importlib
import json
import sys

from research.bear_fixes import common as C

HEAD = "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"


def write_classes() -> None:
    for run_id, (name, base, body, _src, _f) in C.ARMS.items():
        if name in {a[0] for r, a in C.ARMS.items() if r < run_id}:
            continue
        (C.STRAT / "NNNC" / f"{name}.py").write_text(
            f'{HEAD}"""052 bear fix arm {run_id} on {base} (research/bear_fixes/build.py; GENERATED, preregistration.json)."""'
            "\n\nimport sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
            f"from _bear_exits import CascadeCapMixin, ProfitLockMixin  # noqa: E402\nfrom {base} import {base}  # noqa: E402\n\n\n"
            f"class {name}(ProfitLockMixin, CascadeCapMixin, {base}):\n{body or '    pass\n'}")
        bj = json.loads((C.STRAT / "NNNC" / f"{base}.json").read_text())
        bj["strategy_name"] = name
        (C.STRAT / "NNNC" / f"{name}.json").write_text(json.dumps(bj, indent=4) + "\n")


def write_plans() -> dict:
    out = {}
    for run_id, (cls, _b, _body, src, folds) in C.ARMS.items():
        sp = json.loads((C.FOLDS_DIR / src).read_text())
        p = {k: v for k, v in sp.items() if k not in ("folds", "note", "derived_from")}
        p.update(run_id=run_id, base_strategy=cls, derived_from=src,
                 note=f"052 bear fix arm {run_id} (research/bear_fixes/preregistration.json)")
        p["folds"] = [dict(f, strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{run_id}_{f['fold_id']}",
                           status="planned") for f in sp["folds"] if f["fold_id"] in folds]
        if "thresholds" in sp:
            p["thresholds"] = {k: v for k, v in sp["thresholds"].items() if k in folds}
        if len(p["folds"]) != len(folds):
            raise SystemExit(f"REFUSED: {run_id}: {len(p['folds'])} folds, expected {len(folds)}")
        (C.FOLDS_DIR / f"plan_{run_id}.json").write_text(json.dumps(p, indent=1) + "\n")
        out[run_id] = len(p["folds"])
    return out


def check() -> dict:
    from research.nnmt.build_arms import key_of

    for m in [m for m in sys.modules if m.startswith(("NNNC_BF_", "_bear_exits"))]:
        del sys.modules[m]
    keys, bad = {}, []
    for run_id, (cls, base, *_r) in C.ARMS.items():
        ka, kb = key_of(cls), key_of(base)
        keys[cls] = ka
        if ka != kb:
            bad.append(f"model key {cls} {ka} != {base} {kb}")
        a, b = (getattr(importlib.import_module(n), n) for n in (cls, base))
        if a.WIDTH_CUTS != b.WIDTH_CUTS:
            bad.append(f"WIDTH_CUTS {cls} != {base}")
    if bad:
        raise SystemExit("REFUSED:\n  " + "\n  ".join(bad))
    return keys


def main() -> int:
    write_classes()
    print(json.dumps({"plans": write_plans(), "model_keys": check()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
