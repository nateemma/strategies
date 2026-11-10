"""047 T019: for each stage-1 survivor -- forecast split by the mechanical forecaster and challengers I / N
(HGB on mechanical + 037 indicator / new-information columns), each vs its p95 shift null in every era; and
the break-even balanced accuracy by flipping the perfect bit.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.crossing_voi.stage2
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from research.crossing_voi import common as C
from research.crossing_voi import grammar as G
from research.crossing_voi import stats as T
from research.indicator_voi import stats as S
from research.indicator_voi.stage3 import score as split_score

PARTS = C.RESULTS / "stage2_parts"


def bit_hat_trades(f: pd.DataFrame, n: int) -> np.ndarray:
    bh = np.full(n, -1, np.int8)
    g = f[np.isfinite(f["p"].to_numpy())]
    bh[g["tid"].to_numpy()] = (g["p"].to_numpy() > g["base_rate"].to_numpy()).astype(np.int8)
    return bh


def ba_by_era(truth, bh, era) -> dict:
    out = {}
    for e in C.ERAS:
        m = (era == e) & (truth >= 0) & (bh >= 0)
        out[e] = round(S.balanced_accuracy(truth[m], bh[m]), 4) if m.sum() > 20 else None
    return out


def breakeven_curve(truth, net, era, d, u) -> dict:
    m = truth >= 0
    nets = {e: net[m & (era == e)] for e in C.ERAS}
    bs = {e: truth[m & (era == e)] for e in C.ERAS}
    null = S.shift_null(nets, bs, u, confirm=C.CONFIRM, rechoose=False, d_fixed=d)
    p95 = {e: float(np.nanpercentile(null[e], C.P_STAGE2)) for e in C.CONFIRM}
    curve = []
    for qi, q in enumerate(C.BREAKEVEN_Q):
        bas, gains = [], {e: [] for e in C.CONFIRM}
        for k in range(C.BREAKEVEN_SEEDS):
            rng = np.random.default_rng(C.FLIP_SEED0 + 1000 * qi + k)
            flip = rng.random(len(truth)) < q
            b = np.where(m, np.where(flip, 1 - truth, truth), -1).astype(np.int8)
            bas.append(S.balanced_accuracy(truth[m], b[m]))
            for e in C.CONFIRM:
                sel = m & (era == e)
                gains[e].append(S.gain(net[sel], b[sel] == d))
        med = {e: float(np.nanmedian(gains[e])) for e in C.CONFIRM}
        curve.append({"q": q, "ba": round(float(np.nanmean(bas)), 4),
                      **{f"median_gain_{e}": round(med[e], 4) for e in C.CONFIRM},
                      "margin": round(min(med[e] - p95[e] for e in C.CONFIRM), 4)})
    be = T.breakeven(np.array([c["ba"] for c in curve]), np.array([c["margin"] for c in curve]))
    return {"p95": {e: round(v, 4) for e, v in p95.items()}, "curve": curve,
            "breakeven_ba": round(be, 4) if be is not None else None}


def main() -> int:
    from research.crossing_voi.stage0 import forecast, load_rows
    from research.indicator_voi.stage2 import fit_hgb, side_features

    rc = C.refuse([C.STAGE1, C.MECH])
    if rc:
        return rc
    s1 = json.loads(C.STAGE1.read_text())
    sel = list(s1["selection_stage2"])
    tr = pd.read_feather(C.TRADES)
    ev = pd.read_feather(C.EVENTS)
    net, era = tr["net5"].to_numpy(float), tr["era"].to_numpy()
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    if not sel:
        C.write_json(C.STAGE2, {"n_survivors": 0, "rows": {}, "note": "no stage-1 survivor"})
        print("stage 2: no survivors")
        return 0
    t0 = time.time()
    ref = C.key(G.POSITIVE, "up", 16)
    keys = sel + [ref]
    mech = pd.read_feather(C.MECH)
    tr_, rows = load_rows()
    side = side_features(rows)
    by = {}
    for k in keys:
        by.setdefault(k.split("|")[0], []).append(k)
    fc = {"mech": mech[mech["key"].isin(keys)]}
    for name in ("I", "N"):
        f = forecast(by, tr, rows, fit_hgb, side=side[name], tag=name, parts=PARTS)
        fc[name] = f[f["kind"] == "trade"]
    out = {}
    for k in keys:
        truth = ev[k].to_numpy()
        d = s1["rows"][k]["kept_side"] if k in s1["rows"] else s1["controls"]["positive"]["16"]["kept_side"]
        r = {"forecasters": {}}
        for name, f in fc.items():
            bh = bit_hat_trades(f[f["key"] == k], len(tr))
            sc = split_score(net, era, bh, d, u)
            sc["ba"] = ba_by_era(truth, bh, era)
            r["forecasters"][name] = sc
        r["label"] = ("MECHANICAL" if r["forecasters"]["mech"]["pass"] else
                      "FORECAST" if any(r["forecasters"][n]["pass"] for n in ("I", "N")) else None)
        r["breakeven"] = breakeven_curve(truth, net, era, d, u)
        r["reference"] = k == ref
        out[k] = r
        print(f"  {k}: label {r['label']}, break-even BA {r['breakeven']['breakeven_ba']}, "
              f"BA mech {r['forecasters']['mech']['ba']}", flush=True)
    C.write_json(C.STAGE2, {"n_survivors": len(sel), "wall_seconds": round(time.time() - t0), "rows": out})
    print(f"stage 2: {sum(1 for k in sel if out[k]['label'])} / {len(sel)} survivors keep the value")
    return 0


if __name__ == "__main__":
    sys.exit(main())
