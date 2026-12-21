"""091 SC-003: backtests unchanged by the live branches. Re-runs plan_kn_he2s25mx_1m (seed 1) under a new run id and
compares every trade (pair, open, close, stake, exit reason, profit, rates) with the committed run.
  python -m research.live_path.identity plan      -> evaluation/folds/plan_kn_he2s25mx_1m_id091.json
  (run_folds on that plan, seed 1)
  python -m research.live_path.identity compare   -> research/live_path/out/identity.json; exit 1 on any difference
"""
import copy
import json
import sys
from pathlib import Path

import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
from research.kraken_maker import mk  # noqa: E402

REF, NEW = "kn_he2s25mx_1m", "kn_he2s25mx_1m_id091"
FOLDS = STRAT / "evaluation" / "folds"
OUT = Path(__file__).resolve().parent / "out"
COLS = ["fold_id", "pair", "open_date", "close_date", "stake_amount", "exit_reason", "enter_tag", "profit_abs",
        "open_rate", "close_rate", "entry_fill_ms"]


def plan() -> int:
    p = json.loads((FOLDS / f"plan_{REF}.json").read_text())
    q = copy.deepcopy(p)
    q.update(run_id=NEW, derived_from=REF, note="091 SC-003: the same plan re-run after the live branches (byte identity)")
    for f in q["folds"]:
        f.update(arm_tag=f"{NEW}_{f['fold_id']}", status="planned")
    (FOLDS / f"plan_{NEW}.json").write_text(json.dumps(q, indent=1) + "\n")
    print("wrote", f"plan_{NEW}.json")
    return 0


def compare() -> int:
    mk.BOOKS.update({"ref": (REF, 1), "new": (NEW, 1)})
    a, b = (mk.trades(k)[COLS].sort_values(COLS[:3]).reset_index(drop=True) for k in ("ref", "new"))
    same = a.equals(b)
    diff = []
    if not same:
        m = a.merge(b, how="outer", on=COLS, indicator=True)
        diff = m[m._merge != "both"].astype(str).head(40).to_dict("records")
    doc = {"ref": REF, "new": NEW, "trades_ref": len(a), "trades_new": len(b), "identical": bool(same),
           "differences": diff, "pass": bool(same)}
    OUT.mkdir(exist_ok=True)
    (OUT / "identity.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "differences"}))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit({"plan": plan, "compare": compare}[sys.argv[1]]())
