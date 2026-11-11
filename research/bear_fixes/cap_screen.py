"""052 follow-up: a hard loss cap INSIDE the 24 h grace window (grace level is -27%, i.e. effectively no stop).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear_fixes.cap_screen

Same w_free trades and replay as lock_screen. For candles k = 0..95 of a trade (the grace window, 24 h of 15m bars,
the entry candle included) that are still held: the first candle whose low <= cap price exits at
min(cap price, open[k]); result = fill / op - 1 - 2 * fee. After the window the actual path stands (the parent ATR
stop is -2..-4%, already tighter than any cap). No knock-on effects are modelled.
Caps (fixed before running; no others are tried): -5%, -8%, -12%, -3 x atr_pct_roll, -5 x atr_pct_roll (signal bar).
Rule: SCREEN_PASS if replay delta pp > 0 in E0 and >= 0 in early AND late (lock_screen rule).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.bear_fixes import common as C
from research.bear_fixes import lock_screen as LS

OUT = C.STRAT / "research" / "bear_fixes" / "cap_screen.json"
GRACE_BARS = 96
ERAS = ("E0", "early", "late")


def replay_cap(t, p, cap_px) -> dict:
    new = t["profit_abs"].to_numpy(float).copy()
    hit = np.zeros(len(t), bool)
    for k, (op, opens, lows) in enumerate(zip(p["op"], p["opens"], p["lows"])):
        if lows is None or not np.isfinite(cap_px[k]):
            continue
        lv = cap_px[k]
        for j in range(min(GRACE_BARS, len(lows))):
            if lows[j] <= lv:
                hit[k] = True
                new[k] = (min(lv, opens[j]) / op - 1 - 2 * LS.FEE) * float(t["stake_amount"].iloc[k])
                break
    d = (new - t["profit_abs"].to_numpy(float)) * t["scale_pp_per_abs"].to_numpy(float)
    out = {}
    for e in ERAS:
        m = (t["era"] == e).to_numpy()
        w = m & hit & (t["profit_abs"] > 0).to_numpy()
        lo = m & hit & (t["profit_abs"] <= 0).to_numpy()
        out[e] = {"capped": int((m & hit).sum()), "winners_cut": int(w.sum()), "losers_cut": int(lo.sum()),
                  "delta_pp": round(float(d[m].sum()), 3), "winner_cost_pp": round(float(d[w].sum()), 3),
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
    op, atr = p["op"].to_numpy(float), p["atr"].to_numpy(float)
    caps = {f"{c:+.2f}": op * (1 + c) for c in (-0.05, -0.08, -0.12)}
    caps.update({f"-{m}xATR": op * (1 - m * atr) for m in (3.0, 5.0)})
    res = {k: replay_cap(t, p, v) for k, v in caps.items()}
    res["loss_tail"] = {e: {"losers": int(((t["era"] == e) & (t["profit_ratio"] < 0)).sum()),
                            "below_5pct": int(((t["era"] == e) & (t["profit_ratio"] < -0.05)).sum()),
                            "below_5pct_pp": round(float((t["profit_abs"] * t["scale_pp_per_abs"])[
                                (t["era"] == e) & (t["profit_ratio"] < -0.05)].sum()), 3)} for e in ERAS}
    OUT.write_text(json.dumps(res, indent=1))
    print("loss tail:", res["loss_tail"])
    for k in caps:
        r = res[k]
        print(f"{k:>8} pass={r['screen_pass']!s:5} b25={r['b25_delta_usdt']:>8}  " + "  ".join(
            f"{e}: n={r[e]['capped']} w={r[e]['winners_cut']} lo={r[e]['losers_cut']} d={r[e]['delta_pp']} "
            f"(w {r[e]['winner_cost_pp']} lo {r[e]['loser_gain_pp']})" for e in ERAS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
