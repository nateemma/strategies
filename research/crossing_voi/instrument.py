"""047 T010: instrument checks (a) native agreement, (b) ZLEMA truncation causality, (e) 045 table unchanged.
Checks (c)/(d) (controls) are run by stage1. Exit 1 if any fails, 2 if refused.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.crossing_voi.instrument
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.crossing_voi import common as C
from research.crossing_voi import grammar as G
from research.crossing_voi.events import crossings, pair_frame, trade_hash
from research.indicator_screen import panel as P


def native() -> dict:
    agree, jac, n = [], [], 0
    for pair in P.screen_pairs():
        f = pair_frame(pair)
        ok = f["meta:data_ok"].to_numpy() > 0
        u1, d1 = crossings(G.gap(f, "base:macd", "base:macdsignal"))
        u2, d2 = crossings(G.gap(f, "base:macdhist", 0.0))
        same = (u1 == u2) & (d1 == d2)
        agree.append(same[ok].sum())
        n += ok.sum()
        a, b = u1 | d1, u2 | d2
        jac.append(((a & b).sum(), (a | b).sum()))
    ag = float(sum(agree) / n)
    j = float(sum(x for x, _ in jac) / max(1, sum(y for _, y in jac)))
    return {"bars": int(n), "agreement": round(ag, 6), "jaccard_crossing_sets": round(j, 6), "ok": ag >= C.NATIVE_AGREE}


def zlema_causal() -> dict:
    worst, n = 0.0, 0
    for i, pair in enumerate(P.screen_pairs()):
        close = pair_frame(pair)["close"].astype(float)
        full = {k: G.zlema(close, k).to_numpy() for k in (6, 48)}
        js = np.random.default_rng(C.SEED + i).integers(100, len(close), 1000)
        for j in js:
            for k in (6, 48):
                v = G.zlema(close.iloc[:j + 1], k).to_numpy()[-1]
                if np.isfinite(full[k][j]):
                    worst = max(worst, abs(v - full[k][j]) / max(abs(full[k][j]), 1e-12))
                    n += 1
    return {"checks": n, "max_rel_diff": worst, "ok": worst <= 1e-9}


def table() -> dict:
    pr = json.loads(C.PREREG.read_text())
    tr = pd.read_feather(C.TRADES)
    h = trade_hash(tr)
    return {"n": len(tr), "hash": h, "registered": [pr["trade_table"]["n"], pr["trade_table"]["sha1"]],
            "ok": len(tr) == pr["trade_table"]["n"] and h == pr["trade_table"]["sha1"]}


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    out = {"a_native": native(), "e_trade_table": table()}
    print("a, e:", out["a_native"]["ok"], out["e_trade_table"]["ok"], flush=True)
    out["b_zlema_causal"] = zlema_causal()
    out["ok_abe"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    C.write_json(C.INSTRUMENT, out)
    print({k: (v["ok"] if isinstance(v, dict) else v) for k, v in out.items()})
    return 0 if out["ok_abe"] else 1


if __name__ == "__main__":
    sys.exit(main())
