"""052 follow-up: throttle stake on the book's OWN recent realised results (causal, offline, no freqtrade).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear_fixes.throttle_screen

On the 1583 w_free trades (sequential walk-forward test windows), at each trade's open_date the book's realised
record uses only trades with close_date <= open_date. Signals (fixed before running; no others are tried):
  last10   sum of profit_ratio over the last 10 closed trades < 0
  last20   sum of profit_ratio over the last 20 closed trades < 0
  d30      realised pp (profit_abs * scale) over closes in the last 30 days < 0
Actions: stake x 0.5 (half) or x 0 (skip). Replay: profit_abs scales with stake. Knock-on effects (freed wallet,
other entries taking the slot) are NOT modelled.
Controls: per era, 1000 circular shifts of the throttle mask within the era's trade order (seed 52).
Rule: PASS if E0 delta pp > max(0, p95 of the shifted deltas) AND early delta >= 0 AND late delta >= 0.
Calendar check (reported, also binding): FLAG single_episode if > 60% of throttled E0 trades fall in one month.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.bear_fixes import common as C
from research.bear_fixes import lock_screen as LS

OUT = C.STRAT / "research" / "bear_fixes" / "throttle_screen.json"
ERAS = ("E0", "early", "late")
SEED, NSHIFT = 52, 1000


def signals(t: pd.DataFrame) -> dict:
    by_close = t.sort_values("close_date")
    cd = by_close["close_date"].dt.tz_convert(None).to_numpy("datetime64[ns]")
    pr = by_close["profit_ratio"].to_numpy(float)
    pp = (by_close["profit_abs"] * by_close["scale_pp_per_abs"]).to_numpy(float)
    cs_pr, cs_pp = np.concatenate([[0], np.cumsum(pr)]), np.concatenate([[0], np.cumsum(pp)])
    od = t["open_date"].dt.tz_convert(None).to_numpy("datetime64[ns]")
    n = np.searchsorted(cd, od, side="right")                 # closed trades with close <= open
    n30 = np.searchsorted(cd, od - np.timedelta64(30, "D"), side="right")
    out = {}
    for k in (10, 20):
        s = cs_pr[n] - cs_pr[np.maximum(n - k, 0)]
        out[f"last{k}"] = (n >= k) & (s < 0)
    out["d30"] = (n - n30 > 0) & ((cs_pp[n] - cs_pp[n30]) < 0)
    return out


def era_delta(d, t):
    return {e: float(d[(t["era"] == e).to_numpy()].sum()) for e in ERAS}


def evaluate(t, mask, mult, rng) -> dict:
    base = (t["profit_abs"] * t["scale_pp_per_abs"]).to_numpy(float)
    d = base * (mult - 1.0) * mask
    out = {}
    for e in ERAS:
        m = (t["era"] == e).to_numpy()
        idx = np.flatnonzero(m)                                # trades are in open order within the era
        bm, mk = base[idx], mask[idx]
        sh = np.array([(bm * (mult - 1.0) * np.roll(mk, rng.integers(1, len(mk)))).sum() for _ in range(NSHIFT)])
        out[e] = {"throttled": int(mk.sum()), "share": round(float(mk.mean()), 3), "delta_pp": round(float(d[idx].sum()), 3),
                  "p95_shift": round(float(np.quantile(sh, 0.95)), 3)}
    e0 = t[(t["era"] == "E0").to_numpy() & mask]
    months = e0["open_date"].dt.strftime("%Y-%m").value_counts(normalize=True)
    out["e0_top_month"] = [months.index[0], round(float(months.iloc[0]), 3)] if len(months) else None
    out["single_episode"] = bool(len(months) and months.iloc[0] > 0.60)
    od = pd.to_datetime(t["open_date"], utc=True)
    b = ((od >= LS.C_B25[0]) & (od < LS.C_B25[1])).to_numpy()
    out["b25_delta_usdt"] = round(float((t["profit_abs"].to_numpy(float) * (mult - 1.0) * mask)[b].sum()), 2)
    out["pass"] = bool(out["E0"]["delta_pp"] > max(0.0, out["E0"]["p95_shift"]) and out["early"]["delta_pp"] >= 0
                       and out["late"]["delta_pp"] >= 0 and not out["single_episode"])
    return out


def main() -> int:
    t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather")
    for c in ("open_date", "close_date"):
        t[c] = pd.to_datetime(t[c], utc=True)
    t = t.sort_values("open_date").reset_index(drop=True)
    sig = signals(t)
    rng = np.random.default_rng(SEED)
    res = {}
    for s, mask in sig.items():
        for name, mult in (("half", 0.5), ("skip", 0.0)):
            r = evaluate(t, mask, mult, rng)
            res[f"{s}|{name}"] = r
            print(f"{s:>6}|{name:<4} pass={r['pass']!s:5} b25={r['b25_delta_usdt']:>8} top={r['e0_top_month']}  " + "  ".join(
                f"{e}: n={r[e]['throttled']} ({r[e]['share']}) d={r[e]['delta_pp']} p95={r[e]['p95_shift']}" for e in ERAS))
    OUT.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
