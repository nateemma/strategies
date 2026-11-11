"""052 follow-up, option 1: does state AT THE +1% MOMENT separate later losers from later winners, in every era?

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear_fixes.trigger_screen

Population: w_free trades whose high reached open * 1.01 (lock_screen.paths). Outcome: loser = net5 < 0.
Variables, all known at the close of the trigger candle (fixed before running; no others are tried):
  V1 bars_to_trigger        candles from entry to the trigger candle (inclusive)
  V2 trig_close_ret         trigger candle's close / open - 1 (did it close back below +1%?)
  V3 btc_since_entry        BTC close at the trigger close / BTC close at the signal bar - 1
  V4 btc_ret16              BTC 16-bar return to the trigger close
  V5 underwater_others      other open w_free trades with last close / open <= -3% at the trigger close
  V6 atr_entry              atr_pct_roll at the signal bar
Rule (fixed before running):
  S1 per era, AUC(V -> loser). Direction = side of 0.5 in E0. Survives if every era is on the same side AND beyond
     the one-sided p95 of 1000 within-era label shuffles (seed 52).
  S2 survivors only: lock (+0.25% = arm A, and -1%) only when V is on the loser side of its pooled median over all
     triggered trades; SCREEN_PASS if replay delta > 0 in E0 and >= 0 in early AND late (lock_screen rule).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.bear_fixes import common as C
from research.bear_fixes import lock_screen as LS

OUT = C.STRAT / "research" / "bear_fixes" / "trigger_screen.json"
BAR = LS.BAR
SEED, NPERM = 52, 1000
ERAS = ("E0", "early", "late")
VARS = ("bars_to_trigger", "trig_close_ret", "btc_since_entry", "btc_ret16", "underwater_others", "atr_entry")


def _closes(pairs):
    out = {}
    for p in pairs:
        d = pd.read_feather(LS.DATA / f"{p.replace('/', '_')}-15m.feather", columns=["date", "close"])
        d["date"] = pd.to_datetime(d["date"], utc=True)
        out[p] = d.drop_duplicates("date").set_index("date").sort_index()["close"]
    return out


def features(t: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    cl = _closes(sorted(set(t["pair"]) | {"BTC/USDT"}))
    btc = cl["BTC/USDT"]
    f = pd.DataFrame(index=t.index, columns=VARS, dtype=float)
    trig = p["trig"]
    tc = t["open_date"] + (trig.astype(float) + 1) * BAR          # close stamp of the trigger candle
    opens = t[["pair", "open_date", "close_date"]].assign(op=p["op"])
    for i in t.index[trig.notna()]:
        j, now = int(trig[i]), tc[i]
        last = now - BAR                                          # the trigger candle's own row
        f.at[i, "bars_to_trigger"] = j + 1
        f.at[i, "trig_close_ret"] = cl[t.at[i, "pair"]].asof(last) / p.at[i, "op"] - 1
        f.at[i, "btc_since_entry"] = btc.asof(last) / btc.asof(t.at[i, "open_date"] - BAR) - 1
        f.at[i, "btc_ret16"] = btc.asof(last) / btc.asof(last - 16 * BAR) - 1
        o = opens[(opens.index != i) & (opens["open_date"] <= last) & (opens["close_date"] > now)]
        f.at[i, "underwater_others"] = sum(cl[q].asof(last) / op - 1 <= -0.03 for q, op in zip(o["pair"], o["op"]))
        f.at[i, "atr_entry"] = p.at[i, "atr"]
    return f


def auc(x, y):
    r = pd.Series(x).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def s1(f, t, trig_mask) -> dict:
    rng = np.random.default_rng(SEED)
    out = {}
    for v in VARS:
        row = {}
        for e in ERAS:
            m = trig_mask & (t["era"] == e).to_numpy() & f[v].notna().to_numpy()
            x, y = f[v].to_numpy(float)[m], (t["net5"] < 0).to_numpy()[m]
            a = auc(x, y)
            null = np.array([auc(x, rng.permutation(y)) for _ in range(NPERM)])
            row[e] = {"n": int(m.sum()), "losers": int(y.sum()), "auc": round(float(a), 4),
                      "p05": round(float(np.quantile(null, 0.05)), 4), "p95": round(float(np.quantile(null, 0.95)), 4)}
        up = row["E0"]["auc"] > 0.5
        row["direction"] = "high=loser" if up else "low=loser"
        row["survives"] = bool(all((row[e]["auc"] > row[e]["p95"]) if up else (row[e]["auc"] < row[e]["p05"]) for e in ERAS))
        out[v] = row
    return out


def s2(t, p, f, v, up) -> list:
    x = f[v].to_numpy(float)
    med = np.nanmedian(x[p["trig"].notna().to_numpy()])
    on = (x > med) if up else (x < med)                       # NaN -> False -> no lock
    res = []
    for L in (0.0025, -0.01):
        px = np.where(on, p["op"].to_numpy() * (1 + L), np.nan)
        res.append(LS.score(t, p, f"{v}|open{L:+.4f}", px)[0])
    return res


def main() -> int:
    t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather")
    for c in ("open_date", "close_date"):
        t[c] = pd.to_datetime(t[c], utc=True)
    p = LS.paths(t)
    trig_mask = p["trig"].notna().to_numpy()
    f = features(t, p)
    r1 = s1(f, t, trig_mask)
    out = {"triggered": int(trig_mask.sum()), "s1": r1, "s2": {}}
    for v, row in r1.items():
        print(f"{v:>18} {row['direction']:>10} survives={row['survives']!s:5} " + "  ".join(
            f"{e}: auc={row[e]['auc']:.3f} [{row[e]['p05']:.3f},{row[e]['p95']:.3f}] n={row[e]['n']}/{row[e]['losers']}"
            for e in ERAS))
        if row["survives"]:
            out["s2"][v] = s2(t, p, f, v, row["direction"] == "high=loser")
            for r in out["s2"][v]:
                print(f"    S2 {r['level']} pass={r['screen_pass']} " + " ".join(f"{e}={r[e]['delta_pp']}" for e in ERAS))
    OUT.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
