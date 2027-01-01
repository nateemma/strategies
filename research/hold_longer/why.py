"""130, after the fact and not judged: why 127 saw 2.2 / 2.5 % in the 24 hours after a sale and the replay found little.

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -m research.hold_longer.why
"""
import json

import numpy as np
import pandas as pd

from research.hold_longer import hl
from research.squeeze_longs import sl


def main() -> None:
    d, W, V = sl.events("EXIT"), sl.panel("ALL")["flag"], hl.grid()
    d = d[d.day.isin(W.index) & d.half.isin(hl.H)]
    d = d.assign(warned=sl._look(W, d) == 1, volatile=V.to_numpy()[V.index.get_indexer(d.day), V.columns.get_indexer(d.coin)], own=d.exit_reason.isin(hl.SELLS))
    first = []
    for c, g in d.sort_values("at").groupby("coin"):
        free = pd.Timestamp(0)
        for j, t in g["at"].items():
            first.append((j, t >= free))
            free = t + hl.DAY if t >= free else free
    d["first"] = pd.Series(dict(first))
    out = {}
    for e, g in d.groupby("half"):
        m = lambda w: {"sales": int(w.sum()), "rise_24h_pct": round(100 * float(g.y24[w].mean()), 2)}  # noqa: B023, E731
        out[e] = {n: {"all": m(w), "after_stops": m(w & ~g.own), "after_own_sales": m(w & g.own), "own_sales_no_overlap_within_24h": m(w & g.own & g["first"])}
                  for n, w in (("squeeze_flag_of_127", g.warned), ("volatile_130", g.volatile), ("every_sale", pd.Series(True, g.index)))}
        out[e]["squeeze_flags_that_are_volatile_pct"] = round(100 * float(g.volatile[g.warned].mean()), 1)
    (hl.OUT / "why.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
