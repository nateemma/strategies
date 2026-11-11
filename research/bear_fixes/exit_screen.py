"""052 follow-up, option 2 of the trigger screen: EXIT at the next open when the +1% trigger candle closes weakly.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear_fixes.exit_screen

Same w_free trades and replay as lock_screen / trigger_screen. For a triggered trade (trigger candle j), if the
cut fires on trig_close_ret, the trade exits at the OPEN of candle j+1 (result = open[j+1] / op - 1 - 2 * fee),
provided the trade was still held at j+1; otherwise the actual result stands. No knock-on effects are modelled.
Cuts (fixed before running; no others are tried):
  median   trig_close_ret < its pooled median over triggered trades (the S2 cut)
  be       trig_close_ret <= +0.25% (closed back at or below break-even after fees)
Rule: SCREEN_PASS if replay delta pp > 0 in E0 and >= 0 in early AND late (lock_screen rule).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.bear_fixes import common as C
from research.bear_fixes import lock_screen as LS
from research.bear_fixes import trigger_screen as TS

OUT = C.STRAT / "research" / "bear_fixes" / "exit_screen.json"


def replay_exit(t, p, fire) -> dict:
    new = t["profit_abs"].to_numpy(float).copy()
    hit = np.zeros(len(t), bool)
    for k, (op, trig, opens) in enumerate(zip(p["op"], p["trig"], p["opens"])):
        if not fire[k] or trig is None or trig != trig or int(trig) + 1 >= len(opens):
            continue
        hit[k] = True
        new[k] = (opens[int(trig) + 1] / op - 1 - 2 * LS.FEE) * float(t["stake_amount"].iloc[k])
    d = (new - t["profit_abs"].to_numpy(float)) * t["scale_pp_per_abs"].to_numpy(float)
    out = {}
    for e in TS.ERAS:
        m = (t["era"] == e).to_numpy()
        w, lo = m & hit & (t["exit"] == "take_profit").to_numpy(), m & hit & (t["profit_abs"] < 0).to_numpy()
        out[e] = {"exits": int((m & hit).sum()), "tp_cut": int(w.sum()), "losers_cut": int(lo.sum()),
                  "delta_pp": round(float(d[m].sum()), 3), "tp_cost_pp": round(float(d[w].sum()), 3),
                  "loser_gain_pp": round(float(d[lo].sum()), 3)}
    od = pd.to_datetime(t["open_date"], utc=True)
    b = ((od >= LS.C_B25[0]) & (od < LS.C_B25[1])).to_numpy()
    out["b25_delta_usdt"] = round(float((new - t["profit_abs"].to_numpy(float))[b].sum()), 2)
    out["screen_pass"] = bool(out["E0"]["delta_pp"] > 0 and out["early"]["delta_pp"] >= 0 and out["late"]["delta_pp"] >= 0)
    return out


def main() -> int:
    t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather")
    for c in ("open_date", "close_date"):
        t[c] = pd.to_datetime(t[c], utc=True)
    p = LS.paths(t)
    x = TS.features(t, p)["trig_close_ret"].to_numpy(float)
    med = float(np.nanmedian(x))
    res = {"median_value": med,
           "median": replay_exit(t, p, np.nan_to_num(x, nan=np.inf) < med),
           "be": replay_exit(t, p, np.nan_to_num(x, nan=np.inf) <= 0.0025)}
    OUT.write_text(json.dumps(res, indent=1))
    print(f"median cut = {med:+.4f}")
    for k in ("median", "be"):
        r = res[k]
        print(f"{k:>7} pass={r['screen_pass']} b25={r['b25_delta_usdt']}  " + "  ".join(
            f"{e}: n={r[e]['exits']} tp={r[e]['tp_cut']} lo={r[e]['losers_cut']} d={r[e]['delta_pp']} "
            f"(tp {r[e]['tp_cost_pp']} lo {r[e]['loser_gain_pp']})" for e in TS.ERAS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
