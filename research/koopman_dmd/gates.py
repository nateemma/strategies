"""050 R6: eigenvalue gates (045 stage 3, side ON) on the trade's own pair and on BTC; a CANDIDATE must also beat
049's best baseline E0 gain."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.indicator_voi import stats as S
from research.indicator_voi.stage3 import score as s3
from research.koopman_dmd import common as C
from research.koopman_dmd.tradeview import at_trades

NLN_GATES = C.STRAT / "research" / "nonlinear_noisy" / "results" / "gates.json"


def gates_from(q: pd.DataFrame, tag: str) -> dict:
    dm, dc, rho = (q[c].to_numpy(float) for c in ("k_dom_modulus", "k_dom_complex", "k_spectral_radius"))
    ok = np.isfinite(dm) & np.isfinite(dc) & np.isfinite(rho)

    def b(cond):
        return np.where(ok, cond.astype(np.int8), -1).astype(np.int8)
    return {f"C1_{tag}_source_rule": b((dm >= 1) & (dc > 0)), f"C2_{tag}_radius_ge1": b(rho >= 1),
            f"C3_{tag}_dom_decaying": b(dm < 1)}


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    tr = pd.read_feather(C.TRADES)
    cols = ["k_dom_modulus", "k_dom_complex", "k_spectral_radius"]
    own = at_trades(tr, cols)
    btc = at_trades(tr, cols, pair_override="BTC")
    era, net = tr["era"].to_numpy(), tr["net5"].to_numpy(float)
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    base = json.loads(NLN_GATES.read_text())["baseline_e0_gain"]
    rows = {}
    for name, bit in {**gates_from(own, "own"), **gates_from(btc, "btc")}.items():
        r = s3(net, era, bit, 1, u)
        m = bit >= 0
        r["kept_share"] = {e: round(float((bit[m & (era == e)] == 1).mean()), 4) if (m & (era == e)).any() else None for e in C.ERAS}
        excl = m & (bit == 0)
        r["e0_loss_avoided_usdt"] = round(float(-net[excl & (era == "E0")].sum()), 2)
        r["gain_forgone_2023_26_usdt"] = round(float(net[excl & (era != "E0")].sum()), 2)
        r["candidate"] = bool(r["pass"] and r["gain"]["E0"] is not None and r["gain"]["E0"] > base)
        rows[name] = r
    out = {"rows": rows, "baseline_e0_gain_049": base, "candidates": [k for k, r in rows.items() if r["candidate"]]}
    C.write_json(C.RESULTS / "gates.json", out)
    print("gates:", {k: (r["kept_share"], r["pass"]) for k, r in rows.items()}, "candidates", out["candidates"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
