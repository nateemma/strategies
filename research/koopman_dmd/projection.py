"""050 R5: K^k projection of the return observable vs the AR(4) K, k in {4,16,48}: BA of sign vs the trade's own
k-bar return per era; split 'keep if projected > 0' scored with 045 stage 3."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.indicator_voi import stats as S
from research.indicator_voi.stage3 import score as s3
from research.koopman_dmd import common as C
from research.koopman_dmd.tradeview import at_trades

KS = (4, 16, 48)


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    tr = pd.read_feather(C.TRADES)
    q = at_trades(tr, [f"k_proj_{k}" for k in KS] + [f"ar_proj_{k}" for k in KS])
    era, net = tr["era"].to_numpy(), tr["net5"].to_numpy(float)
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    rows = {}
    for k in KS:
        y = q[f"fwd_{k}"].to_numpy(float)
        r = {}
        for name in ("k", "ar"):
            p = q[f"{name}_proj_{k}"].to_numpy(float)
            ba = {}
            for e in C.ERAS:
                m = (era == e) & np.isfinite(p) & np.isfinite(y) & (y != 0)
                ba[e] = round(S.balanced_accuracy((y[m] > 0).astype(int), (p[m] > 0).astype(int)), 4) if m.sum() > 20 else None
            bit = np.where(np.isfinite(p), (p > 0).astype(np.int8), -1).astype(np.int8)
            r[name] = {"ba": ba, "split": s3(net, era, bit, 1, u)}
        r["lead"] = bool(r["k"]["split"]["pass"] and all(r["k"]["ba"][e] is not None and r["ar"]["ba"][e] is not None
                                                         and r["k"]["ba"][e] > r["ar"]["ba"][e] for e in C.ERAS))
        rows[str(k)] = r
    out = {"rows": rows, "leads": [k for k, r in rows.items() if r["lead"]]}
    C.write_json(C.RESULTS / "projection.json", out)
    print("projection:", {k: (r["k"]["ba"], r["ar"]["ba"], r["k"]["split"]["pass"]) for k, r in rows.items()}, "leads", out["leads"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
