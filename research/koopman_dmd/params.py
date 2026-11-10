"""050 R2: dictionary scales per pair from 2021 (>= 90 days), else the log-median of qualifying alts. No P&L."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.koopman_dmd import common as C


def scales_of(d: pd.DataFrame) -> dict:
    lc = np.log(d["close"].to_numpy(float))
    r = np.diff(lc)
    ema = pd.Series(lc).ewm(span=48, adjust=False).mean().to_numpy()
    lv = np.log1p(d["volume"].to_numpy(float))
    return {"s_r": float(np.nanstd(r)), "s_m": float(np.nanstd(lc - ema)), "mu_v": float(np.nanmean(lv)),
            "s_v": float(np.nanstd(lv))}


def main() -> int:
    out = {}
    for p in C.PAIRS:
        d = C.load(p)
        d = d[d["date"] < C.FIT_END]
        q = len(d) >= C.FIT_MIN_DAYS * 96 * 0.9
        out[p] = {"qualified": bool(q), "n_bars_2021": int(len(d)), **(scales_of(d) if q else {})}
    quals = [p for p in C.ALTS if out[p]["qualified"]]
    for p in C.PAIRS:
        if not out[p]["qualified"]:
            out[p].update({k: (float(np.exp(np.median(np.log([out[q][k] for q in quals])))) if k != "mu_v"
                               else float(np.median([out[q][k] for q in quals]))) for k in ("s_r", "s_m", "mu_v", "s_v")},
                          pooled_from=quals)
    C.write_json(C.PARAMS, {"fit_range": ["2021-01-01", "2021-12-31"], "qualified": quals, "pairs": out})
    print(f"params: qualified {quals}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
