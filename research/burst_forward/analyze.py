"""048 T007/T009: the pre-registered reading (R4) and the mechanism table (R6) -> reading.json.

INSTRUMENT_FAILED short-circuits: no forward P&L difference is computed.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.burst_forward import common as C


def boot_ci(x: np.ndarray, seed: int = C.SEED, n: int = C.N_BOOT, stat=np.sum) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    s = stat(x[idx], axis=1)
    return [round(float(np.percentile(s, 5)), 4), round(float(np.percentile(s, 95)), 4)]


def decide(diff_pp: float, placebo_diff_pp: float, ci90: list[float], n_burst: int) -> str:
    if n_burst < C.MIN_BURST:
        return "INCONCLUSIVE"
    if diff_pp > 0 and placebo_diff_pp < diff_pp:
        return "CONSISTENT"
    if diff_pp < 0 and ci90[1] < 0:
        return "INCONSISTENT"
    return "INCONCLUSIVE"


def pp(run_id: str) -> tuple[float, int]:
    from evaluation.pool import pool

    p = pool(C.plan(run_id))
    return round(sum(f["return_pct"] or 0.0 for f in p["per_fold"]), 4), int(p["n_trades_pooled"])


def mechanism(w: pd.DataFrame, burst: np.ndarray) -> dict:
    out = {}
    for label, adj in (("5bp", 0.0), ("15bp", 0.003)):
        r = 1e4 * (w["profit_ratio"].to_numpy(float) - adj)
        row = {}
        for name, m in (("burst", burst), ("calm", ~burst)):
            x = r[m]
            row[name] = {"n": int(m.sum()), "bp": round(float(x.mean()), 1) if len(x) else None,
                         "ci90": boot_ci(x, stat=np.mean) if len(x) > 1 else None}
        rb, rc = r[burst], r[~burst]
        if len(rb) > 1 and len(rc) > 1:
            rng = np.random.default_rng(C.SEED)
            d = [rng.choice(rb, len(rb)).mean() - rng.choice(rc, len(rc)).mean() for _ in range(C.N_BOOT)]
            row["diff_bp"] = round(float(rb.mean() - rc.mean()), 1)
            row["diff_ci90"] = [round(float(np.percentile(d, 5)), 1), round(float(np.percentile(d, 95)), 1)]
        out[label] = row
    return out


def main() -> int:
    from research.burst_sizer.instrument import trades

    bad = C.refusals(C.ORDER)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    ins = json.loads(C.INSTRUMENT.read_text()) if C.INSTRUMENT.exists() else {"ok": False}
    out = {"rule_commit": C._git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT))),
           "instrument_ok": bool(ins.get("ok"))}
    if not ins.get("ok"):
        out["reading"] = "INSTRUMENT_FAILED"
        C.write_json(C.READING, out)
        print("READING: INSTRUMENT_FAILED")
        return 0
    w, s, pl = (trades(r) for r in ("fwd_width_b150w", "fwd_sizer_b150w", "fwd_placebo_b150w"))
    m = s.merge(w[["pair", "open_date", "profit_abs", "stake_amount"]], on=["pair", "open_date"], suffixes=("", "_w"))
    burst = s["enter_tag"].astype(str).str.endswith(":burst").to_numpy()
    mb = m["enter_tag"].astype(str).str.endswith(":burst").to_numpy()
    pw, nw = pp("fwd_width_b150w")
    ps, ns = pp("fwd_sizer_b150w")
    pp_pl, npl = pp("fwd_placebo_b150w")
    d_usdt = (m["profit_abs"] - m["profit_abs_w"]).to_numpy(float)
    ci = boot_ci(d_usdt)
    diff_pp, pl_diff = round(ps - pw, 4), round(pp_pl - pw, 4)
    mult = m["stake_amount"] / m["stake_amount_w"]
    wb = w.merge(s[["pair", "open_date", "enter_tag"]], on=["pair", "open_date"], how="left")
    wburst = wb["enter_tag"].astype(str).str.endswith(":burst").to_numpy()
    out.update(
        reading=decide(diff_pp, pl_diff, ci, int(burst.sum())),
        pp={"width": pw, "sizer": ps, "placebo": pp_pl}, trades={"width": nw, "sizer": ns, "placebo": npl},
        n_burst=int(burst.sum()), burst_share=round(float(burst.mean()), 4) if len(burst) else None,
        diff_pp=diff_pp, placebo_diff_pp=pl_diff, diff_usdt=round(float(d_usdt.sum()), 4), ci90_usdt=ci,
        realised_mult={"burst": round(float(mult[mb].mean()), 4) if mb.any() else None,
                       "calm": round(float(mult[~mb].mean()), 4) if (~mb).any() else None},
        capital_ratio=round(float(s["stake_amount"].mean() / w["stake_amount"].mean()), 4),
        capital_warning=bool(abs(s["stake_amount"].mean() / w["stake_amount"].mean() - 1) > 0.15),
        blocked_share=round(1 - len(m) / len(w), 4) if len(w) else None,
        open_at_end=int((pd.to_datetime(w["close_date"], utc=True) >= pd.Timestamp(C.TEST_END, tz="UTC")
                         - pd.Timedelta(minutes=C.BAR_MIN)).sum()),
        mechanism_width_trades=mechanism(w, wburst))
    C.write_json(C.READING, out)
    print(f"READING: {out['reading']}  sizer-width {diff_pp:+.2f} pp (90% CI {ci} USDT), placebo-width {pl_diff:+.2f}, "
          f"n {nw}, burst {out['n_burst']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
