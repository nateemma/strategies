"""058 promotion (US5, FR-020/021): the committed rule in research/flh/preregistration.json "promotion", per cell and era.
Exploratory if the rule's last commit is newer than the matrix's first card. Promotes nothing by itself: a promoted
cell earns a backtested arm (Constitution III), after confirmation on every scored fold."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _commit_time(path: Path) -> int | None:
    t = subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(path)], cwd=path.parent, capture_output=True,
                       text=True).stdout.strip()
    return int(t) if t else None


def decide(row: dict) -> dict:
    cond = {}
    for e in ("early", "late"):
        r = row[e]
        cond[f"{e}_ret_ci_above_chance"] = r["ret"][1][0] is not None and r["ret"][1][0] > 0.5
        cond[f"{e}_beats_linear"] = None not in (r["ret"][0], r["lin"][0]) and r["ret"][0] > r["lin"][0]
        cond[f"{e}_beats_tree"] = None not in (r["ret"][0], r["tree"][0]) and r["ret"][0] > r["tree"][0]
        cond[f"{e}_top_decile_positive"] = r["top10"] is not None and r["top10"] > 0
    return {"conditions": cond, "promoted": all(cond.values()),
            "diff_ci": {e: {"m_lin": row[e]["m_lin"][1], "m_tree": row[e]["m_tree"][1]} for e in ("early", "late")}}


def promote(matrix_path: str) -> dict:
    from research.flh.cells import PREREG, load_matrix
    from research.flh.readout import cell_row
    from research.model_check.core.store import RUNS

    m = load_matrix(matrix_path)
    rule_t = _commit_time(PREREG)
    firsts = [(RUNS / f"flh__{c.hash()}__{m.name}" / "report.json") for c in m.cells]
    first = min((p.stat().st_mtime for p in firsts if p.exists()), default=None)
    out = {"matrix": m.name, "exploratory": bool(rule_t is None or (first is not None and rule_t > first)),
           "cells": []}
    for c in m.cells:
        row = cell_row(c, c.hash(), m.name)
        if row is None:
            continue
        d = decide(row)
        out["cells"].append({"hash": row["hash"], "cell": f"{c.label} {c.inputs} W{c.window} {c.arch}/{c.size} s{c.seed}",
                             "folds": c.folds, **d,
                             "status": ("PROMOTED (provisional: confirm on all folds)" if d["promoted"] and c.folds == "screen"
                                        else "PROMOTED" if d["promoted"] else "not promoted")})
    (HERE / "matrices" / f"{m.name}.promotion.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    for c in out["cells"]:
        if c["promoted"]:
            print(f"{c['status']}: {c['cell']} ({c['hash']})")
    print(f"{sum(c['promoted'] for c in out['cells'])} / {len(out['cells'])} promoted"
          f"{' (EXPLORATORY: rule committed after the first card)' if out['exploratory'] else ''}")
    return out
