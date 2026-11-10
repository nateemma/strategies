"""045 T015: stage 3 -- does splitting the trades by a causal forecast of the bit keep the value?

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.stage3

For every stage-1 survivor and forecaster (P, I, N): kept = trades whose forecast bit equals stage 1's
direction d; gain per era over the era's mean (trades with a forecast); null = 1000 circular shifts of the
forecast bit within era, direction fixed. Pass: gain > max(0, null p95) in every era.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.indicator_voi import common as C
from research.indicator_voi import stats as S

OUT = C.RESULTS / "stage3.json"


def score(net: np.ndarray, era: np.ndarray, bit_hat: np.ndarray, d: int, u: dict) -> dict:
    m = bit_hat >= 0
    nets = {e: net[m & (era == e)] for e in C.ERAS}
    bs = {e: bit_hat[m & (era == e)] for e in C.ERAS}
    null = S.shift_null(nets, bs, u, confirm=C.ERAS, rechoose=False, d_fixed=d)
    r = {"gain": {}, "null_p95": {}, "n_kept": {}, "n": {}}
    for e in C.ERAS:
        keep = bs[e] == d
        r["gain"][e] = round(S.gain(nets[e], keep), 4) if len(keep) else None
        r["null_p95"][e] = round(float(np.nanpercentile(null[e], 95)), 4) if len(keep) else None
        r["n_kept"][e], r["n"][e] = int(keep.sum()), int(len(keep))
    r["pass"] = bool(all(r["gain"][e] is not None and np.isfinite(r["gain"][e])
                         and r["gain"][e] > max(0.0, r["null_p95"][e]) for e in C.ERAS))
    return r


def main() -> int:
    s1p, fp = C.RESULTS / "stage1.json", C.RESULTS / "forecasts.feather"
    rc = C.refuse_unless_registered([s1p, fp])
    if rc:
        return rc
    s1 = json.loads(s1p.read_text())
    tr = pd.read_feather(C.RESULTS / "trades.feather")
    f = pd.read_feather(fp)
    net, era = tr["net5"].to_numpy(), tr["era"].to_numpy()
    u = S.shift_u()
    out = {}
    for c in s1["survivors"]:
        d = s1["columns"][c]["direction"]
        rows = {}
        for fc, g in f[f["column"] == c].groupby("forecaster"):
            bh = np.full(len(tr), -1, np.int8)
            bh[g["tid"].to_numpy()] = g["bit_hat"].to_numpy()
            rows[fc] = score(net, era, bh, d, u)
        out[c] = {"forecasters": rows, "candidate": any(r["pass"] for r in rows.values())}
    cands = sorted(c for c, r in out.items() if r["candidate"])
    C.write_json(OUT, {"n_survivors": len(out), "candidates": cands, "columns": out})
    print(f"stage 3: {len(cands)} / {len(out)} survivors pass: {cands}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
