"""050 T005: full-dictionary K, AR(4) K and the baselines for every pair -> results/series/<pair>.feather. No P&L."""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

import utils.KoopmanDMD as KD
import utils.StateFilters as SF
from research.koopman_dmd import baselines as B
from research.koopman_dmd import common as C


def run_pair(d: pd.DataFrame, sc: dict) -> pd.DataFrame:
    bars = SF.bar_index(d["date"])
    c, v = d["close"].to_numpy(float), d["volume"].to_numpy(float)
    full, _ = KD.run(c, v, bars, sc, "full")
    ar, _ = KD.run(c, v, bars, sc, "ar")
    out = {"date": d["date"].to_numpy(), "close": c}
    for k, x in full.items():
        if np.ndim(x) == 1:
            out[f"k_{k}"] = x
    for k in ("spectral_radius", "dom_modulus", "dom_log_period", "pred1_u", "proj_4", "proj_16", "proj_48"):
        out[f"ar_{k}"] = ar[k]
    r = np.r_[np.nan, np.diff(np.log(c))]
    r[np.r_[False, np.diff(bars) != 1]] = np.nan
    out["b_ar1"] = B.ew_ar1(r / sc["s_r"])
    out["b_vr16"] = B.vr16(r)
    out["b_rv96"] = B.rv96(r)
    out["b_garch_pers"] = B.garch_persistence(d["date"], r)
    df = pd.DataFrame(out)
    gap = np.r_[0, np.diff(bars)] - 1
    warm = np.zeros(len(df), bool)
    warm[:C.WARMUP] = True
    for i in np.where(gap > C.GAP_FLAG_BARS)[0]:
        warm[i:i + C.GAP_WARMUP] = True
    df["warmup"] = warm
    return df


def main() -> int:
    P = json.loads(C.PARAMS.read_text())["pairs"]
    C.SERIES.mkdir(parents=True, exist_ok=True)
    times = {}
    for p in C.PAIRS:
        t0 = time.time()
        df = run_pair(C.load(p), P[p])
        df.to_feather(C.SERIES / f"{p}.feather")
        times[p] = round(time.time() - t0, 1)
        print(f"  {p}: {len(df)} bars {times[p]}s", flush=True)
    C.write_json(C.RESULTS / "series.json", {"seconds": times, "total_seconds": round(sum(times.values()), 1)})
    print(f"series: {sum(times.values()):.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
