"""127, after the fact and not judged: does the rise after flagged exits come from a few days?

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.squeeze_longs.after
"""
import json

import numpy as np

from research.squeeze_longs import sl


def main() -> None:
    out: dict = {}
    for ask in sl.ASK:
        d, W = sl.events(ask), sl.panel("ALL")["flag"]
        d = d[d.day.isin(W.index)]
        d = d.assign(flag=sl._look(W, d))
        for e, g in d.groupby("half"):
            f = g[g.flag == 1]
            days = f.groupby("day").y.agg(["sum", "size"]).sort_values("sum", ascending=False)
            rest = lambda n: g[~g.day.isin(days.index[:n])]  # noqa: E731
            m = lambda x, k: round(100 * float(x.y[x.flag == k].mean()), 2)  # noqa: E731
            out[f"{ask} {e}"] = {"flagged_days": len(days), "median_flagged_pct": round(100 * float(f.y.median()), 2), "median_not_flagged_pct": round(100 * float(g.y[g.flag == 0].median()), 2),
                                 "per_day_mean_flagged_pct": round(100 * float((days["sum"] / days["size"]).mean()), 2), "best_days": [str(x.date()) for x in days.index[:3]],
                                 **{f"without_best_{n}_days": {"flagged": m(rest(n), 1), "not_flagged": m(rest(n), 0)} for n in (1, 3, 5)}}
    (sl.OUT / "after.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(f"{k} {json.dumps(v)}" for k, v in out.items()))


if __name__ == "__main__":
    main()
