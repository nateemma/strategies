"""057 model check CLI (contracts/cli.md).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check <predict|inputs|score|card|all> \
        --adapter <name> --plan <plan> [--extra-plan <plan> ...] [--folds f02,f08] [--replay-bars 200]

Exit codes: 0 card/step written (any verdict), 2 refused (the message names why), 1 error.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from research.model_check import pipeline as P
from research.model_check.core.spec import Refused


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m research.model_check")
    ap.add_argument("command", choices=("predict", "replay", "inputs", "score", "card", "all"))
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--extra-plan", action="append", default=[])
    ap.add_argument("--folds", default=None, help="comma-separated fold ids (default: every declared fold)")
    ap.add_argument("--replay-bars", type=int, default=None)
    ap.add_argument("--prereg", default=str(P.PREREG))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    try:
        cx = P.Context(a.adapter, a.plan, a.extra_plan, a.folds.split(",") if a.folds else None,
                       Path(a.prereg), Path(a.out) if a.out else None)
        bars = a.replay_bars or cx.prereg["replay"]["bars"]
        steps = ["predict", "inputs", "score", "card"] if a.command == "all" else [a.command]
        for s in steps:
            if s == "predict":
                P.predict(cx, bars)
            elif s == "replay":
                P.replay_only(cx, bars)
            elif s == "inputs":
                P.inputs(cx)
            elif s == "score":
                rep = P.score(cx)
                for h, r in rep["heads"].items():
                    print(f"{h}: {r['verdict']['verdict']} {r['verdict']['conditions']}")
            else:
                print(f"card -> {P.card(cx)}")
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
