"""043 T019: magnitude-noise k per nominal BA, by bisection on the census candidates (all windows
pooled, seeds 1-3 averaged). Writes calibration.json; generate.py reads k from it.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.leak_oracle.calibrate
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.leak_oracle import census
from research.leak_oracle import common as C
from utils import LeakOracle as LO

SEEDS = (1, 2, 3)
TOL = 0.005


def balanced_accuracy(true, pred) -> float:
    true, pred = np.asarray(true, bool), np.asarray(pred, bool)
    p, n = true.sum(), (~true).sum()
    if p == 0 or n == 0:
        return float("nan")
    return float(((pred & true).sum() / p + (~pred & ~true).sum() / n) / 2)


def normals(df: pd.DataFrame, seed: int) -> np.ndarray:
    z = np.empty(len(df))
    for pair, idx in df.groupby("pair").indices.items():
        z[idx] = LO.bar_normal(seed, pair, df["date"].iloc[idx])
    return z


def ba_at(df: pd.DataFrame, zs: list[np.ndarray], k: float) -> float:
    r, s, bit = df["r"].to_numpy(), df["sigma"].to_numpy(), df["bit"].to_numpy()
    cfg = {"mode": "magnitude", "k": k, "seed": 0}
    return float(np.mean([balanced_accuracy(bit, LO.oracle_bits(r, s, cfg, None, z)) for z in zs]))


def solve(df: pd.DataFrame, zs, target: float, lo=0.0, hi=64.0, iters=60) -> tuple[float, float]:
    for _ in range(iters):
        mid = (lo + hi) / 2
        if ba_at(df, zs, mid) > target:
            lo = mid
        else:
            hi = mid
    k = (lo + hi) / 2
    return k, ba_at(df, zs, k)


def calibrate(df: pd.DataFrame, targets) -> dict:
    df = df[(df["window"] != "") & np.isfinite(df["r"]) & np.isfinite(df["sigma"])].reset_index(drop=True)
    zs = [normals(df, s) for s in SEEDS]
    out = {}
    for t in targets:
        k, ba = solve(df, zs, float(t))
        if abs(ba - t) > TOL:
            raise SystemExit(f"calibration missed BA {t}: k={k} gives {ba}")
        out[f"{t:.2f}"] = {"k": k, "achieved_BA": round(ba, 4)}
    return {"rows": int(len(df)), "seeds": list(SEEDS), "levels": out}


def main(argv=None) -> int:
    df = census.load()
    res = calibrate(df, C.prereg()["grid"]["magnitude_nominal_BA"])
    doc = {"census_sha": census.sha(), "k": {b: v["k"] for b, v in res["levels"].items()}, **res}
    C.write_json(C.CALIBRATION, doc)
    for b, v in res["levels"].items():
        print(f"BA {b}: k={v['k']:.4f} achieved {v['achieved_BA']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
