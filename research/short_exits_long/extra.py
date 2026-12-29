"""121, after the verdict, reported only: drawdown book by book, a separate recount, and how few days the gain rests on

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_exits_long.extra
"""
import json

import numpy as np
import pandas as pd

from research.short_exits_long import sel
from research.short_unseen import su


def recount(seed: int, clock: int) -> dict:
    """the exit rule again, one trade at a time from the raw candles"""
    L, out = sel.longs(seed), dict.fromkeys(sel.ERAS, 0.0)
    for c, g in L.groupby("coin"):
        d = su.raw(c)[0]
        lc = np.log(d.close.asfreq("15min").ffill())
        lc = lc[lc.index.minute == 45]
        lc = lc[(lc.index.hour + 1) % 4 == clock]                                 # last close before each check
        full = np.log(d.close.asfreq("15min").ffill())
        h = lc - full.rolling(672).min().reindex(lc.index)
        on = (h.rolling(540, min_periods=360).rank(pct=True) <= .1) & (lc - full.shift(96).reindex(lc.index) < 0)
        hit = on[on].index + pd.Timedelta("15min")
        for t in g.itertuples():
            x = hit[(hit > t.o) & (hit < t.z)]
            if len(x):
                legs = 2 - int(t.maker)
                out[t.era] += t.stake * (sel.spot(c)[x[0]] / t.rate - 1 - .002 - .0001 * legs) - t.net
    return {e: round(v / 100 / su.ERA[e][2], 2) for e, v in out.items()}


def main() -> None:
    K = [(s, c) for s in sel.SEEDS for c in su.CLOCKS]
    r: dict = {"recount_seed1": {c: recount(1, c) for c in su.CLOCKS}}
    dd: dict = {k: [] for k in ("long", "exit", "wait", "flip", "apart")}
    X = []
    for s, c in K:
        L, o = sel.longs(s), su.table(su.grid(c))
        x = sel.with_exit(L, c)
        X.append(x[x.cut].assign(gain=lambda d: (d.net - d.kept) / 800, day=lambda d: d.z.dt.normalize()))
        for k, d in (("long", L), ("exit", x), ("wait", sel.both(L, c, False)), ("flip", sel.both(L, c, True))):
            dd[k].append(sel.drawdown(d, 1))
        for p in range(3):
            q = o[(o.panel == p) & o.era.isin(sel.ERAS)]
            dd["apart"].append(sel.drawdown(pd.concat([L[["era", "z", "net"]], pd.DataFrame({"era": q.era, "z": q.close, "net": 900 * q.y})]), 1))
    r["drawdown_single_books"] = {k: {e: {"mean": round(float(np.mean([x[e] for x in v])), 1), "worst": max(x[e] for x in v)} for e in ("y22", "2022_to_late")} for k, v in dd.items()}
    X = pd.concat(X)
    r["exit_gain_total_pts"] = {e: {"all": round(float(g.gain.sum()), 1), "without_5_best_days": round(float(g.gain.sum() - g.groupby("day").gain.sum().nlargest(5).sum()), 1),
                                    "best_days": g.groupby("day").gain.sum().nlargest(3).round(1).rename(lambda d: str(d.date())).to_dict()} for e, g in X.groupby("era")}
    r["exit_gain_by_quarter_pts"] = X.groupby(X.z.dt.to_period("Q").astype(str)).gain.sum().round(1).to_dict()
    (sel.OUT / "extra.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, indent=1, default=str))


if __name__ == "__main__":
    main()
