"""058 forward-label harness CLI (specs/058-forward-label-harness/contracts/cli.md).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.flh <command> ...

Exit codes: 0 ok, 1 error, 2 bad arguments / unknown name, 3 busy, 4 label self-test failed, 5 gate missing / failed,
6 memory pre-flight refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _busy_ok() -> None:
    from research.flh.cells import PREREG
    from research.model_check.core.busy import require_heavy_ok

    require_heavy_ok(PREREG)


def main(argv=None) -> int:
    from research.flh.registry import Unknown
    from research.flh.train import MemoryRefused
    from research.model_check.core.spec import Refused

    ap = argparse.ArgumentParser(prog="python -m research.flh")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-cache")
    b.add_argument("--inputs", nargs="*", default=[])
    b.add_argument("--labels", nargs="*", default=[])
    c = sub.add_parser("cell")
    for k, d in (("--label", None), ("--inputs", None), ("--arch", None)):
        c.add_argument(k, required=True)
    c.add_argument("--window", type=int, default=16)
    c.add_argument("--size", default="m")
    c.add_argument("--recipe", default="production")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--folds", default="screen")
    c.add_argument("--matrix", default="adhoc")
    m = sub.add_parser("matrix")
    m.add_argument("--matrix", required=True)
    m.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("repro")
    r.add_argument("--folds", default=None, help="subset (a subset run is never a PASS)")
    g = sub.add_parser("diagnose")
    g.add_argument("--label", default=None)
    g.add_argument("--inputs", default=None)
    g.add_argument("--window", type=int, default=None)
    g.add_argument("--variants", default=None)
    pr = sub.add_parser("promote")
    pr.add_argument("--matrix", required=True)
    t = sub.add_parser("table")
    t.add_argument("--matrix", required=True)
    t.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build-cache":
            from research.flh.inputs import build_inputs, build_labels

            for n in a.inputs:
                print(f"inputs {n} -> {build_inputs(n)}")
            bad = 0
            for n in a.labels:
                d, st = build_labels(n)
                print(f"labels {n} -> {d} selftest {st}")
                bad += bool(st and not st["pass"])
            return 4 if bad else 0
        if a.cmd == "cell":
            from research.flh.cells import Cell
            from research.flh.runner import run_cell

            _busy_ok()
            run_cell(Cell(label=a.label, inputs=a.inputs, window=a.window, arch=a.arch, size=a.size,
                          recipe=a.recipe, seed=a.seed, folds=a.folds), a.matrix)
            return 0
        if a.cmd == "matrix":
            from research.flh.matrix import run_matrix

            if not a.dry_run:
                _busy_ok()
            return run_matrix(a.matrix, dry_run=a.dry_run)
        if a.cmd == "repro":
            from research.flh.repro import run as repro_run

            _busy_ok()
            return 0 if repro_run(a.folds.split(",") if a.folds else None)["pass"] else 5
        if a.cmd == "diagnose":
            from research.flh.diagnose import run as diag_run
            from research.flh.repro import require_pass

            _busy_ok()
            require_pass()
            diag_run(a.label, a.inputs, a.window, a.variants)
            return 0
        if a.cmd == "promote":
            from research.flh.promote import promote

            promote(a.matrix)
            return 0
        if a.cmd == "table":
            from research.flh.readout import table

            print(table(a.matrix, a.out))
            return 0
    except Unknown as e:
        print(f"UNKNOWN: {e}")
        return 2
    except MemoryRefused as e:
        print(f"MEMORY REFUSED: {e}")
        return 6
    except Refused as e:
        print(f"REFUSED: {e}")
        return 3 if "heavy job" in str(e) else 5 if "gate" in str(e) else 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
