"""122: test periods, the short list each one uses (plan R8), the extra months of candles that needs, and 117's rule replayed on those lists.

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.long_short.lists fetch|replay
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.rv_unseen import rv
from research.short_side import ss
from research.short_unseen import su

HERE = Path(__file__).resolve().parent
FOLDS = HERE.parents[1] / "evaluation" / "folds"
MAN = HERE / "manifest_15m.json"
END = "20261125"                       # nothing of 2026-12-28 and later (FR-014)
if MAN.exists():
    su.MAN = MAN


@lru_cache(1)
def periods() -> dict:
    """name -> (first day, last day, list month, group); the walk-forward folds, the four quarters of 2022 and f15"""
    out = {}
    for g in ("y22", "wf", "f15"):
        for f in json.loads((FOLDS / f"plan_gl_he2s25_{g}_1.json").read_text())["folds"]:
            a, z = f["test_timerange"].split("-")
            out[f"{'y22_' if g == 'y22' else ''}{f['fold_id']}"] = (a, min(z, END), f"{a[:4]}-{a[4:6]}", g)
    return out


def short_list(p: str) -> list:
    return su.UNI[periods()[p][2]]


def fetch() -> int:
    need = {(s, str(pd.Period(m) + k)) for m, v in su.UNI.items() for s in v for k in range(-4, 2)}
    need |= {(s, str(pd.Period(periods()[p][2]) + k)) for p in periods() for s in short_list(p) for k in range(-4, 5)}
    rv.download({(s, m) for s, m in need if m <= rv.MONTHS[-1]}, set(), MAN)
    return 0


def replay(clock: int) -> pd.DataFrame:
    """117's rule on each period's list, starting every period without open shorts; a short runs to its own exit"""
    rows = []
    for p, (a, z, _, g) in periods().items():
        t = pd.date_range(pd.Timestamp(a), pd.Timestamp(z), freq="4h", inclusive="left") + pd.Timedelta(hours=clock)
        t = t[t < pd.Timestamp(z)]
        for s in short_list(p):
            k = su.coin(s, clock)
            free = None
            for r in k[k.index.isin(t) & (k.sig == 1)].itertuples():
                if free is not None and r.Index < free:
                    continue
                free = r.Index + pd.Timedelta(hours=4 * r.busy)
                rows.append((p, g, s, r.Index, r.close, r.why, r.y, r.fund))
    d = pd.DataFrame(rows, columns=["period", "group", "coin", "open", "close", "why", "y", "fund"])
    d["era"] = np.select([d.open < "2023-01-01", d.open < "2024-12-21", d.open < "2026-09-07"], ["y22", "early", "late"], "f15")
    return d


def yr(d: pd.DataFrame, stake: float = 300, books: int = 1) -> dict:
    return {e: round(stake / 100 * float(d.y[d.era == e].sum()) / n / books, 2) for e, (_, _, n) in su.ERA.items()}


def main() -> int:
    R = {c: replay(c) for c in su.CLOCKS}
    monthly = {c: su.table(su.grid(c)) for c in su.CLOCKS}
    d, m = pd.concat(R.values()), pd.concat(monthly.values())
    out = {"basis": "%/yr of a 10,000 wallet at 300 a short, up to 30 at once; totals for 2022 and f15; 118's costs",
           "one_list_per_period": yr(d, books=4), "by_clock": {c: yr(x) for c, x in R.items()},
           "monthly_lists_as_118": yr(m, books=4), "trades": d.groupby("era").size().div(4).round().to_dict(),
           "coins_stopped_while_listed": sorted(d.coin[d.why == 3].unique())}
    (HERE / "out" / "replay.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"fetch": fetch, "replay": main}[sys.argv[1]]())
