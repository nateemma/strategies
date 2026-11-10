"""049 screen (d), R7: market-level bear gates as width-book trade splits (045 stage-3 rule, side = ON): kept
trades' gain over the era's book > 0 and > p95 of 1000 shifts in EVERY era; a CANDIDATE must also beat both
baselines' E0 gain (BTC atr_pct_roll < its 2021 median; BTC close >= 0.9 x 30-day max).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonlinear_noisy.gates
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from research.indicator_voi import stats as S
from research.indicator_voi.stage3 import score
from research.nonlinear_noisy import common as C
from research.nonlinear_noisy.tradeview import build


def gate_bits(q: pd.DataFrame) -> dict[str, np.ndarray]:
    def b(cond, ok):
        return np.where(ok, cond.astype(np.int8), -1).astype(np.int8)
    v = q["btc_kf_velocity_z"].to_numpy(float)
    br = q["breadth_velocity_z"].to_numpy(float)
    ms = q["btc_ms_p_high_var"].to_numpy(float)
    it = q["btc_imm_p_turbulent"].to_numpy(float)
    own = q["kf_velocity_z"].to_numpy(float)
    atr = q["btc_atr_pct_roll"].to_numpy(float)
    dd = q["btc_drawdown_ratio"].to_numpy(float)
    return {"G1_btc_vel_pos": b(v > 0, np.isfinite(v)), "G2_btc_vel_gt_m1": b(v > -1, np.isfinite(v)),
            "G3_breadth_vel_pos": b(br > 0, np.isfinite(br)), "G4_btc_ms_calm": b(ms < 0.5, np.isfinite(ms)),
            "G5_btc_imm_not_turb": b(it < 0.5, np.isfinite(it)), "G6_own_vel_gt_m1": b(own > -1, np.isfinite(own)),
            "B1_btc_atr_low": b(atr < q.attrs["btc_atr_2021_median"], np.isfinite(atr)),
            "B2_btc_no_drawdown": b(dd >= 0.9, np.isfinite(dd))}


def main() -> int:
    rc = C.refuse()
    if rc:
        return rc
    t0 = time.time()
    tr = pd.read_feather(C.TRADES)
    q = build(tr)
    era, net = tr["era"].to_numpy(), tr["net5"].to_numpy(float)
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    rows = {}
    for name, bit in gate_bits(q).items():
        r = score(net, era, bit, 1, u)
        m = bit >= 0
        r["kept_share"] = {e: round(float((bit[m & (era == e)] == 1).mean()), 4) if (m & (era == e)).any() else None
                           for e in C.ERAS}
        excl = m & (bit == 0)
        r["e0_loss_avoided_usdt"] = round(float(-net[excl & (era == "E0")].sum()), 2)
        r["gain_forgone_2023_26_usdt"] = round(float(net[excl & (era != "E0")].sum()), 2)
        rows[name] = r
    b_e0 = max(rows["B1_btc_atr_low"]["gain"]["E0"], rows["B2_btc_no_drawdown"]["gain"]["E0"])
    for name, r in rows.items():
        r["beats_baselines_e0"] = bool(not name.startswith("B") and r["gain"]["E0"] > b_e0)
        r["candidate"] = bool(r["pass"] and r["beats_baselines_e0"])
    out = {"rows": rows, "baseline_e0_gain": b_e0, "candidates": [k for k, r in rows.items() if r["candidate"]],
           "claim3_holds": any(rows[k]["candidate"] for k in ("G1_btc_vel_pos", "G2_btc_vel_gt_m1", "G3_breadth_vel_pos", "G6_own_vel_gt_m1")),
           "wall_seconds": round(time.time() - t0)}
    C.write_json(C.RESULTS / "gates.json", out)
    print(f"gates: candidates {out['candidates']}; claim 3 (slope gates) holds {out['claim3_holds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
