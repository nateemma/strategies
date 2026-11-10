"""049 screen (c), R6: filter quantities at the signal bar as width-book trade splits (047's stage-1 rule:
raw and decile-stratified gain > p99 in late and E0), against atr_pct_roll and the dymi burst baselines.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonlinear_noisy.quantities
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.crossing_voi import stats as T
from research.crossing_voi.stage1 import score
from research.indicator_voi import stats as S
from research.nonlinear_noisy import common as C
from research.nonlinear_noisy.tradeview import PAIR_Q, build

QUANTS = PAIR_Q + ("btc_kf_velocity_z", "btc_ms_p_high_var")
BASELINES = ("atr_pct_roll", "burst")
RANDOM_SEED = 4900


def median_bit(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    out = np.full(len(v), -1, np.int8)
    if ok.any():
        out[ok] = (v[ok] > np.median(v[ok])).astype(np.int8)
    return out


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    t0 = time.time()
    tr = pd.read_feather(C.TRADES)
    q = build(tr)
    era, n5, n15 = tr["era"].to_numpy(), tr["net5"].to_numpy(float), tr["net15"].to_numpy(float)
    fwd = tr["fwd_ret"].to_numpy(float)
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    ctl_pos = score(median_bit(fwd), fwd, era, n5, n15, u)
    rnd = np.where(np.isfinite(fwd), (np.random.default_rng(RANDOM_SEED).random(len(tr)) < 0.5).astype(np.int8), -1)
    ctl_rnd = score(rnd.astype(np.int8), fwd, era, n5, n15, u)
    ok = bool(ctl_pos["pass_raw"] and not ctl_rnd["pass"])
    out = {"controls": {"positive_fwd24": ctl_pos, "random": ctl_rnd, "ok": ok}, "rows": {}}
    if not ok:
        C.write_json(C.RESULTS / "quantities.json", {**out, "instrument_ok": False})
        print("INSTRUMENT_FAILED (controls)")
        return 1
    burst = q["burst"].to_numpy()
    atr = q["atr_pct_roll"].to_numpy()
    for name in QUANTS + BASELINES:
        v = q[name].to_numpy(float)
        bit = (np.where(np.isfinite(v), v, -1).astype(np.int8) if name == "burst" else median_bit(v))
        r = score(bit, fwd, era, n5, n15, u)
        m = bit >= 0
        r["matched"] = round(float(m.mean()), 4)
        ok_a = m & np.isfinite(atr)
        ok_b = m & np.isfinite(burst)
        r["rho_atr"] = round(float(spearmanr(v[ok_a], atr[ok_a])[0]), 4) if ok_a.sum() > 20 else None
        r["rho_burst"] = round(float(spearmanr(v[ok_b], burst[ok_b])[0]), 4) if ok_b.sum() > 20 else None
        bd = {}
        for e in C.CONFIRM:
            sel = m & (era == e) & np.isfinite(burst)
            keep = bit[sel] == r["kept_side"]
            bd[e] = round(T.stratified_gain(n5[sel], keep, burst[sel].astype(np.int8)), 4) if sel.any() else None
        r["gain_within_burst_strata"] = bd
        out["rows"][name] = r
    passed = [k for k in QUANTS if out["rows"][k]["pass"]]
    out.update(instrument_ok=True, passed=passed, baselines_pass=[k for k in BASELINES if out["rows"][k]["pass"]],
               wall_seconds=round(time.time() - t0))
    C.write_json(C.RESULTS / "quantities.json", out)
    print(f"quantities: pass {passed}; baselines pass {out['baselines_pass']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
