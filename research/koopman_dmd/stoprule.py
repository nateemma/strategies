"""050 R3 stop rule: online one-step R^2 (vs a zero forecast) of the return observable, full K vs AR(4) K, per era;
and of the squared-return observable, full K vs an EW AR(1) of squares."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.koopman_dmd import common as C
from research.nonlinear_noisy.frontier import END, START


def r2(y, f):
    m = np.isfinite(y) & np.isfinite(f)
    return float(1 - np.sum((y[m] - f[m]) ** 2) / np.sum(y[m] ** 2)) if m.sum() > 100 else None


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    acc = {e: {"y": [], "full": [], "ar": [], "ysq": [], "fsq": [], "ar1sq": []} for e in C.ERAS}
    for p in C.ALTS:
        s = pd.read_feather(C.SERIES / f"{p}.feather")
        d = pd.to_datetime(s["date"], utc=True)
        keep = ((d >= START) & (d < END)).to_numpy() & ~s["warmup"].to_numpy(bool)
        era = C.era_of_date(d)
        y = s["k_u"].shift(-1).to_numpy()
        ysq = s["k_sq"].shift(-1).to_numpy()
        sq = s["k_sq"]
        phi = ((sq * sq.shift(1)).ewm(halflife=960, adjust=False, ignore_na=True).mean()
               / (sq.shift(1) ** 2).ewm(halflife=960, adjust=False, ignore_na=True).mean())
        ar1sq = (phi * sq).to_numpy()
        for e in C.ERAS:
            m = keep & (era == e)
            a = acc[e]
            a["y"].append(y[m]); a["full"].append(s["k_pred1_u"].to_numpy()[m]); a["ar"].append(s["ar_pred1_u"].to_numpy()[m])
            a["ysq"].append(ysq[m]); a["fsq"].append(s["k_pred1_sq"].to_numpy()[m]); a["ar1sq"].append(ar1sq[m])
    res = {}
    for e, a in acc.items():
        c = {k: np.concatenate(v) for k, v in a.items()}
        res[e] = {"r2_return_full": r2(c["y"], c["full"]), "r2_return_ar4": r2(c["y"], c["ar"]),
                  "r2_sq_full": r2(c["ysq"], c["fsq"]), "r2_sq_ar1": r2(c["ysq"], c["ar1sq"]), "n": int(np.isfinite(c["y"]).sum())}
    lift = all(res[e]["r2_return_full"] is not None and res[e]["r2_return_full"] > max(0.0, res[e]["r2_return_ar4"]) for e in C.ERAS)
    C.write_json(C.RESULTS / "stoprule.json", {"by_era": res, "lift_adds_return_information": bool(lift)})
    print(f"stoprule: lift adds return information {lift}; {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
