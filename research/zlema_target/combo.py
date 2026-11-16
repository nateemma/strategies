"""056h (combo_prereg.json): combined R-score + pair ATR% sizer on the tgt_raw16 book.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.combo
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd

from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target.build import HERE
from research.zlema_target.placebo import trades_frame

PREREG = HERE / "combo_prereg.json"
OUT = HERE / "combo_verdict.json"
DRAWS, BOOT = 10_000, 2000


def fold_weights(raw: np.ndarray, folds: np.ndarray, ok: np.ndarray) -> np.ndarray:
    w = np.ones(len(raw))
    for f in np.unique(folds[ok]):
        idx = np.flatnonzero((folds == f) & ok)
        w[idx] = raw[idx] * len(idx) / raw[idx].sum()
    return w


def main() -> int:
    if not subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
                          text=True).stdout.strip() or subprocess.run(
            ["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
            text=True).stdout.strip():
        raise SystemExit("REFUSED: combo_prereg.json is not committed and clean")
    t = trades_frame()
    doc, conds = {}, []
    for era in ("early", "late"):
        rng = np.random.default_rng(1)
        e = t[t.era == era].reset_index(drop=True)
        stake = e.stake_amount.astype(float).to_numpy()
        n5 = e.profit_abs.astype(float).to_numpy() - stake * 2 * 5 / 1e4
        n15 = e.profit_abs.astype(float).to_numpy() - stake * 2 * 15 / 1e4
        ok = e["score"].notna().to_numpy()
        folds = e.fold_id.to_numpy()
        r, a = e["R_hi"].to_numpy(bool), e["atr_pct_roll_hi"].to_numpy(bool)
        nhi = r.astype(int) + a.astype(int)
        wc = fold_weights(np.choose(nhi, [0.5, 1.0, 2.0]).astype(float), folds, ok)
        wr = fold_weights(np.where(r, 1.5, 0.5), folds, ok)
        wa = fold_weights(np.where(a, 1.5, 0.5), folds, ok)
        comb = float((wc * n5).sum())
        sims = np.full(DRAWS, float(n5[~ok].sum()))
        for f in np.unique(folds[ok]):
            idx = np.flatnonzero((folds == f) & ok)
            perm = rng.random((DRAWS, len(idx))).argsort(axis=1)
            sims += (wc[idx][perm] * n5[idx]).sum(axis=1)
        days, inv = np.unique(pd.to_datetime(e.open_date, utc=True).dt.floor("D").to_numpy(), return_inverse=True)
        pick = rng.integers(0, len(days), size=(BOOT, len(days)))

        def diff_ci(w2):
            agg = np.zeros(len(days))
            np.add.at(agg, inv, (wc - w2) * n5)
            return I.ci(agg[pick].sum(axis=1)), round(float(((wc - w2) * n5).sum()), 2)

        ci_r, d_r = diff_ci(wr)
        ci_a, d_a = diff_ci(wa)
        p = float((sims >= comb).mean())
        cells = {}
        for k, lab in enumerate(("neither", "one", "both")):
            m = ok & (nhi == k)
            cells[lab] = {"n": int(m.sum()), "per_trade_net5": round(float(n5[m].mean()), 4) if m.any() else None}
        per_fold = {f: round(float(((wc - 1) * n5)[folds == f].sum()), 2) for f in np.unique(folds[ok])}
        res = {"n": int(len(e)), "unscored": int((~ok).sum()), "unsized_net5": round(float(n5.sum()), 2),
               "R_sized_net5": round(float((wr * n5).sum()), 2), "ATR_sized_net5": round(float((wa * n5).sum()), 2),
               "combined_net5": round(comb, 2), "random_mean": round(float(sims.mean()), 2), "random_p": round(p, 4),
               "combined_minus_R": d_r, "combined_minus_R_ci": ci_r,
               "combined_minus_ATR": d_a, "combined_minus_ATR_ci": ci_a,
               "unsized_net15": round(float(n15.sum()), 2), "combined_net15": round(float((wc * n15).sum()), 2),
               "cells": cells, "per_fold_combined_minus_unsized": per_fold}
        conds += [comb > n5.sum() and p < 0.05, ci_r[0] > 0, ci_a[0] > 0]
        doc[era] = res
        print(era, json.dumps(res), flush=True)
    doc["verdict"] = "PASS" if all(conds) else "FAIL"
    doc["conditions"] = dict(zip([f"{e}_{c}" for e in ("early", "late") for c in ("a_vs_random", "b_vs_R", "c_vs_ATR")],
                                 [bool(c) for c in conds]))
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("verdict", doc["verdict"], doc["conditions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
