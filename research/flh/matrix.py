"""058 matrix runner (US4): expand a committed matrix file, skip complete cells, run the rest one at a time (busy check
between cells), log per-cell outcomes; refuses unless the reproduction gate is PASS."""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_matrix(path: str, dry_run: bool = False, require_gate: bool = True) -> int:
    from research.flh.cells import is_complete, load_matrix
    from research.flh.repro import require_pass
    from research.flh.runner import run_cell

    m = load_matrix(path)
    if require_gate and not dry_run:
        require_pass()
    log = HERE / "matrices" / f"{m.name}.log.jsonl"
    todo = []
    for c in m.cells:
        h = c.hash()
        done = is_complete(h, c.fold_ids(), m.name)
        todo.append((c, h, done))
    print(f"matrix {m.name}: {len(todo)} cells, {sum(d for *_, d in todo)} complete", flush=True)
    if dry_run:
        for c, h, d in todo:
            print(f"  {'done' if d else 'todo'} {h} {c.label} {c.inputs} W{c.window} {c.arch}/{c.size} seed{c.seed}")
        return 0
    for c, h, d in todo:
        if d:
            continue
        from research.model_check.core.busy import busy

        while busy():
            print("   waiting: another heavy job is running", flush=True)
            time.sleep(120)
        t0 = time.time()
        try:
            line = run_cell(c, m.name)
            rec = {"hash": h, "status": "ok", **line}
        except Exception as e:               # one cell's failure never stops the matrix; it is logged and retried next run
            rec = {"hash": h, "status": "error", "error": f"{type(e).__name__}: {e}",
                   "trace": traceback.format_exc()[-2000:]}
            print(f"   cell {h} FAILED: {rec['error']}", flush=True)
        rec.update(cell=c.__dict__, seconds=round(time.time() - t0, 1))
        with log.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    return 0
