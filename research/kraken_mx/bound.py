"""086 follow-up: perfect-foresight bound on the post-or-take decision (descriptive, no rule; reads only 086 outputs).

Oracle: every exit post that fell back to a taker sale is instead sold as a taker at the decision close (what HE2 + S25
did); every post that filled stays a maker fill. The gain over MX is the most any fill / direction model could add.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_mx.bound
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from research.kraken_mx import mx

OUT = mx.OUT / "bound.json"


def oracle(t: pd.DataFrame, ev: dict) -> tuple[pd.Series, pd.DataFrame]:
    """extra profit per trade if each fallback had been sold at its decision close (taker both ways: same fee and spread)"""
    add, rows = pd.Series(0.0, index=t.index), []
    for i, p, o, amt, cr in zip(t.index, t.pair, t.open_date, t.stake_amount / t.open_rate, t.close_rate):
        es = ev.get((p, o.isoformat()), [])
        if any(e["event"] == "fill" for e in es):
            continue
        fb = [e for e in es if e["event"] == "fallback_fill"]
        if not fb:
            continue
        pt = next(e["post_time"] for e in reversed(es) if e["event"] == "fallback")
        post = next(e for e in es if e["event"] == "post" and e["time"] == pt)
        assert abs(fb[-1]["price"] / cr - 1) < 1e-6, (p, o, fb[-1]["price"], cr)  # the fallback fill is the trade's exit
        d = float(amt) * (post["close"] - cr)  # taker fee and spread on both sides; the fee on the price gap is ignored
        add[i] = d
        rows.append({"bp": 1e4 * (post["close"] / cr - 1), "usd": d})
    return add, pd.DataFrame(rows)


def main() -> int:
    if not json.loads((mx.OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: 086 instrument failed")
        return 1
    res = {"basis": "as 086 verdict (Kraken net, fixed 10k wallet, 1-minute detail); oracle = fallbacks sold at the decision close",
           "seeds": {}}
    for s in mx.SEEDS:
        row = {}
        for p in ("wf", "y22", "f15"):
            b = mx.BOOK[p].format(s=s)
            t, ev = mx.M1.trades(b), mx._events(b)
            w = mx.net(t, mx._xm(t, ev))
            add, d = oracle(t, ev)
            wo = w.copy()
            wo["net"] = w.net + add.reindex(w.index).to_numpy()
            f = {"wf": mx._pct, "y22": mx._y22, "f15": mx._f15}[p]
            r = {"MX": f(w), "oracle": f(wo), "fallbacks": int(len(d)), "exits": int(len(t)),
                 "fallback_cost_bp_mean": round(float(d.bp.mean()), 1) if len(d) else None,
                 "fallback_cost_usd": round(float(d.usd.sum()), 1) if len(d) else 0.0,
                 "maker_fee_saving_usd": round(float(w.net.sum() - mx.net(t).net.sum()), 1)}
            if p == "wf":
                r["bound_pts"] = {e: round(r["oracle"][e] - r["MX"][e], 2) for e in r["MX"]}
            row[p] = r
        res["seeds"][str(s)] = row
    res["seed_mean_bound_pts"] = {e: round(float(np.mean([res["seeds"][str(s)]["wf"]["bound_pts"][e] for s in mx.SEEDS])), 2)
                                  for e in res["seeds"]["1"]["wf"]["bound_pts"]}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
