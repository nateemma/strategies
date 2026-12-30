"""122: the reported side numbers (nothing here decides the verdict).

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -m research.long_short.extras
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from research.long_short import lists as L
from research.long_short import parity as P
from research.long_short.run import RUNS, plan
from research.long_short.verdict import N_PL, OUT, book, fall, moved, n_books, yr


def main() -> None:
    r: dict = {}
    pl, real = pd.DataFrame([moved(i) for i in range(N_PL)]), moved(-1)
    r["copies_beaten_pct_by_period"] = {e: round(100 * float((pl[e] < real[e]).mean()), 1) for e in pl}
    try:
        real_rec = P.recorded
        P.recorded = lambda p, s: real_rec(p, s, "gl_vt")
        rec = [P.compare(p, s, "par_vt")[0] for p in L.periods() for s in (1, 2)]
        r["default_long_side_vs_recorded"] = {k: round(sum(x[k] for x in rec), 1) for k in rec[0]}
    finally:
        P.recorded = real_rec
    r["learned_vs_frozen"] = {n: {"net": yr(book(n), n_books(n)), "largest_fall": fall(book(n)), "trades": len(book(n))} for n in ("long_l", "long_d")}
    js = [json.loads((RUNS / "learn" / f"{j['period']}_s{j['seed']}_c0.json").read_text()) for j in plan("learn")]
    r["learned_numbers"] = {k: {"learned_mean": round(float(np.mean([x[k] for x in js])), 4), "frozen_mean": round(float(np.mean([x["frozen"][k] for x in js])), 4),
                                "largest_gap": round(float(max(abs(x[k] - x["frozen"][k]) for x in js)), 4)} for k in ("cut", "threshold")}
    r["spot_vs_futures_long"] = {n: yr(book(n), n_books(n)) for n in ("parity", "long")}
    sw = {}
    for j in plan("switch"):
        d = pd.read_feather(RUNS / j["name"] / f"{j['period']}_s1_c{j['clock']}.feather")
        sw[j["name"][3:]] = d
    k = ["pair", "open_date", "close_date", "exit_reason"]
    b = sw["base"]
    r["switches"] = {n: {"longs": int((~d.is_short).sum()), "shorts": int(d.is_short.sum()), "same_trades_as_base": len(d.merge(b[k], on=k)), "profit": round(float(d.profit_abs.sum()), 1),
                         "stakes": round(float(d.stake_amount.sum()), 0), "exits": d.exit_reason.value_counts().head(6).to_dict()} for n, d in sw.items()}
    rej = {}
    for n in ("both", "both_d", "both_x"):
        rej[n] = sum(json.loads((RUNS / n / f"{j['period']}_s{j['seed']}_c{j['clock']}.json").read_text())["rejected"] for j in plan(n)) // n_books(n)
    r["refused_signals_per_book"] = rej
    use = {}
    for n in ("long", "long_d", "both", "both_d"):
        g = book(n)
        g = g[(g.seed == 1) & (g.clock == 0)]
        ev = pd.concat([pd.Series(g.stake_amount.values, g.open_date.values), pd.Series(-g.stake_amount.values, g.close_date.values)]).groupby(level=0).sum().sort_index().cumsum()
        dur = (g.close_date - g.open_date).dt.total_seconds()
        days = (g.close_date.max() - g.open_date.min()).total_seconds()
        use[n] = {"mean_pct": round(float((g.stake_amount * dur).sum() / days / 100), 1), "most_pct": round(float(ev.max() / 100), 1)}
    r["money_in_use"] = use
    (OUT / "extras.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, indent=1, default=str))


if __name__ == "__main__":
    main()
