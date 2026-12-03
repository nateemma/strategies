"""076: option-flow gates and splits on the width book's trades in the free window (preregistration.json).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.option_flow.screen

Refuses unless preregistration.json is committed and clean.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.indicator_voi import stats as S
from research.leak_oracle import common as LC
from research.nonlinear_noisy.tradeview import build as tradeview
from research.option_flow import common as C

W = ("A", "B")


def _null(net, keep, u) -> np.ndarray:
    idx = S.shift_index(len(net), u)
    kb = keep[idx]
    n1 = kb.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (kb @ net) / n1 - net.mean()


def gate(net, win, bit, u) -> dict:
    """bit: 1 keep, 0 cut, -1 undefined; gain vs circular-shift null per window; PASS iff > max(0, p95) in A and B."""
    r = {"gain": {}, "p95": {}, "kept_share": {}, "n": {}, "coverage": {}}
    for w in W:
        m = (win == w) & (bit >= 0)
        keep = bit[m] == 1
        r["coverage"][w] = round(float(m.sum() / (win == w).sum()), 4)
        r["n"][w], r["kept_share"][w] = int(m.sum()), round(float(keep.mean()), 3)
        r["gain"][w] = round(S.gain(net[m], keep), 3)
        r["p95"][w] = round(float(np.nanpercentile(_null(net[m], keep, u[w]), 95)), 3)
    r["pass"] = bool(all(np.isfinite(r["gain"][w]) and r["gain"][w] > max(0.0, r["p95"][w]) for w in W))
    r["excluded"] = bool(min(r["coverage"].values()) < 0.95)
    return r


def split(net, win, bit, u) -> dict:
    a = (win == "A") & (bit >= 0)
    side = S.choose_direction(net[a], bit[a])
    m = (win == "B") & (bit >= 0)
    keep = bit[m] == side
    g = S.gain(net[m], keep)
    p99 = float(np.nanpercentile(_null(net[m], keep, u["B"]), 99))
    return {"side": side, "gain_A": round(S.gain(net[a], bit[a] == side), 3), "gain_B": round(g, 3),
            "p99_B": round(p99, 3), "kept_share_B": round(float(keep.mean()), 3), "pass": bool(np.isfinite(g) and g > p99)}


def main() -> int:
    bad = LC.refusals((), prereg=C.PREREG)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    tr = pd.read_feather(C.TRADES)
    sig = pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True))
    pop = (sig >= C.POP[0]) & (sig < C.POP[1])
    tr, sig = tr[pop].reset_index(drop=True), sig[pop]
    win = np.where(sig < C.SPLIT, "A", "B")
    reg = pd.read_feather(C.REGIME).set_index("date")
    at = reg.reindex(sig).reset_index(drop=True)
    net, fwd = tr["net5"].to_numpy(float), tr["fwd_ret"].to_numpy(float)
    rng = np.random.default_rng(C.SEED)
    u = {w: rng.random(C.N_SHIFTS) for w in W}

    med = pd.Series(fwd).groupby(win).transform("median").to_numpy()
    ctl = {"ctl_fwd": gate(net, win, np.where(np.isfinite(fwd), (fwd > med).astype(np.int8), -1), u),
           "ctl_random": gate(net, win, (np.random.default_rng(7600).random(len(tr)) < 0.8).astype(np.int8), u)}
    ok = bool(ctl["ctl_fwd"]["pass"] and not ctl["ctl_random"]["pass"])
    b25 = ((sig >= pd.Timestamp("2025-10-06", tz="UTC")) & (sig < pd.Timestamp("2026-07-01", tz="UTC")))
    out = {"instrument": {"ok": ok, **ctl}, "n": {w: int((win == w).sum()) for w in W},
           "book_net": {w: round(float(net[win == w].sum()), 1) for w in W}}
    if not ok:
        out["verdict"] = "INSTRUMENT_FAILED"
        C.write_json(C.RESULTS / "screen.json", out)
        print("INSTRUMENT_FAILED", {k: v["pass"] for k, v in ctl.items()})
        return 1

    tv = tradeview(pd.read_feather(C.TRADES))[pop].reset_index(drop=True)
    atr = tv["btc_atr_pct_roll"].to_numpy(float)
    dv = pd.read_feather(C.HERE.parent / "dvol_gate" / "results" / "regime.feather").set_index("date")
    dvz = dv["dvol_z90"].reindex(sig).to_numpy(float)
    rows = {}
    for f in C.FEATURES:
        z = at[f"{f}_z90"].to_numpy(float)
        ok_ = np.isfinite(z)
        g = np.where(ok_, (z <= 1).astype(np.int8), -1).astype(np.int8)
        opp = np.where(ok_, 1 - g, -1).astype(np.int8)
        sb = np.where(ok_, (z > 0).astype(np.int8), -1).astype(np.int8)
        sp = lambda x: round(float(pd.Series(z[ok_ & np.isfinite(x)]).corr(pd.Series(x[ok_ & np.isfinite(x)]), "spearman")), 3)
        rows[f] = {"gate": gate(net, win, g, u), "gate_opposite_descriptive": gate(net, win, opp, u),
                   "split": split(net, win, sb, u),
                   "b25_cut_net": round(float(net[b25 & (g == 0)].sum()), 1),
                   "spearman_dvol_z90": sp(dvz), "spearman_btc_atr": sp(atr)}
    passes = [f"{f}:gate" for f in C.FEATURES if rows[f]["gate"]["pass"] and not rows[f]["gate"]["excluded"]] + \
             [f"{f}:split" for f in C.FEATURES if rows[f]["split"]["pass"] and not rows[f]["gate"]["excluded"]]
    out.update({"rows": rows, "passes": passes, "verdict": "SIGNAL" if passes else "NO_SIGNAL"})
    C.write_json(C.RESULTS / "screen.json", out)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
