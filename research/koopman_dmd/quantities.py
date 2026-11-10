"""050 R4: spectral quantities at the signal bar as width-book trade splits (047 stage-1 rule) vs persistence and
volatility baselines; Spearman with baselines; partial Spearman with net5 controlling for atr_pct_roll."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from research.crossing_voi import stats as T
from research.crossing_voi.stage1 import score
from research.indicator_voi import stats as S
from research.koopman_dmd import common as C
from research.koopman_dmd.tradeview import at_trades
from research.nonlinear_noisy.quantities import median_bit
from research.nonlinear_noisy.tradeview import build as nln_build

QUANTS = ("k_spectral_radius", "k_dom_modulus", "k_dom_log_period", "k_dom_damping", "k_vol_mode_modulus",
          "k_vol_mode_amp", "k_dom_energy_share")
BASE = ("b_ar1", "b_vr16", "b_rv96", "b_garch_pers")
RANDOM_SEED = 5000


def partial_spearman(x, y, z):
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if m.sum() < 50:
        return None
    rx, ry, rz = (rankdata(a[m]) for a in (x, y, z))
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return round(float(np.corrcoef(ex, ey)[0, 1]), 4)


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    tr = pd.read_feather(C.TRADES)
    q = at_trades(tr, QUANTS + BASE)
    nl = nln_build(tr)
    q["atr_pct_roll"], q["burst"] = nl["atr_pct_roll"].to_numpy(), nl["burst"].to_numpy()
    era, n5, n15 = tr["era"].to_numpy(), tr["net5"].to_numpy(float), tr["net15"].to_numpy(float)
    fwd = tr["fwd_ret"].to_numpy(float)
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    ctl_pos = score(median_bit(fwd), fwd, era, n5, n15, u)
    rnd = np.where(np.isfinite(fwd), (np.random.default_rng(RANDOM_SEED).random(len(tr)) < 0.5).astype(np.int8), -1).astype(np.int8)
    ctl_rnd = score(rnd, fwd, era, n5, n15, u)
    ok = bool(ctl_pos["pass_raw"] and not ctl_rnd["pass"])
    out = {"controls": {"positive_fwd24": ctl_pos, "random": ctl_rnd, "ok": ok}, "rows": {}, "instrument_ok": ok}
    if not ok:
        C.write_json(C.RESULTS / "quantities.json", out)
        print("INSTRUMENT_FAILED (controls)")
        return 1
    atr, burst = q["atr_pct_roll"].to_numpy(float), q["burst"].to_numpy(float)
    for name in QUANTS + BASE + ("atr_pct_roll", "burst"):
        v = q[name].to_numpy(float)
        bit = np.where(np.isfinite(v), v, -1).astype(np.int8) if name == "burst" else median_bit(v)
        r = score(bit, fwd, era, n5, n15, u)
        m = np.isfinite(v)
        r["rho"] = {b: (round(float(spearmanr(v[m & np.isfinite(q[b].to_numpy(float))], q[b].to_numpy(float)[m & np.isfinite(q[b].to_numpy(float))])[0]), 3)
                        if (m & np.isfinite(q[b].to_numpy(float))).sum() > 50 else None) for b in BASE + ("atr_pct_roll", "burst") if b != name}
        r["partial_rho_net_given_atr"] = {e: partial_spearman(v[era == e], n5[era == e], atr[era == e]) for e in C.ERAS}
        bd = {}
        for e in C.CONFIRM:
            sel = (bit >= 0) & (era == e) & np.isfinite(burst)
            bd[e] = round(T.stratified_gain(n5[sel], bit[sel] == r["kept_side"], burst[sel].astype(np.int8)), 4) if sel.any() else None
        r["gain_within_burst_strata"] = bd
        out["rows"][name] = r
    out["passed"] = [k for k in QUANTS if out["rows"][k]["pass"]]
    out["baselines_pass"] = [k for k in BASE + ("atr_pct_roll", "burst") if out["rows"][k]["pass"]]
    C.write_json(C.RESULTS / "quantities.json", out)
    print(f"quantities: pass {out['passed']}; baselines pass {out['baselines_pass']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
