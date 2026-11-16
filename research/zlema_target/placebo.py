"""056g (placebo_prereg.json): the 056f R-score sizer vs volatility placebos, standalone and stratified.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.placebo
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd

from research.burst_forward.dymi import dymi_period
from research.zlema_oracle import predict as P
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target import sizer as S
from research.zlema_target.build import FOLDS, HERE

PREREG = HERE / "placebo_prereg.json"
OUT = HERE / "placebo_verdict.json"
DRAWS = 10_000


def sized(n5: np.ndarray, hi: np.ndarray, groups: np.ndarray, ok: np.ndarray, rng) -> tuple[float, np.ndarray]:
    """1.5/0.5 weights rescaled within each group of scored trades; unscored keep weight 1. Returns (sized, sims)."""
    total, sims = float(n5[~ok].sum()), np.full(DRAWS, float(n5[~ok].sum()))
    for g in np.unique(groups[ok]):
        idx = np.flatnonzero((groups == g) & ok)
        h, v = hi[idx], n5[idx]
        w = np.where(h, 1.5, 0.5)
        total += float((w * len(w) / w.sum() * v).sum())
        k = int(h.sum())
        if 0 < k < len(idx):
            r = rng.random((DRAWS, len(idx))).argsort(axis=1) < k
            wr = np.where(r, 1.5, 0.5)
            sims += (wr * len(idx) / wr.sum(axis=1, keepdims=True) * v).sum(axis=1)
        else:
            sims += v.sum()
    return total, sims


def trades_frame() -> pd.DataFrame:
    """tgt_raw16 trades f01-f14 with R score/hi and the volatility controls at each trade's signal bar."""
    d, full = S.frame()
    full["dymi_period"] = np.nan
    for pair in full["pair"].unique():
        m = (full["pair"] == pair).to_numpy()
        raw = pd.read_feather(P.DATA / f"{pair.replace('/', '_')}-15m.feather").sort_values("date").reset_index(drop=True)
        full.loc[m, "dymi_period"] = dymi_period(raw["close"].astype(float)).to_numpy()
    tr = zo._trades(json.loads((FOLDS / "plan_tgt_raw16.json").read_text()))
    tr = tr[tr.fold_id != "f00"].reset_index(drop=True)
    tr["sig"] = pd.to_datetime(tr.open_date, utc=True) - pd.Timedelta(minutes=15)
    t = tr.merge(full.rename(columns={"date": "sig"}), on=["pair", "sig"], how="left")
    assert len(t) == len(tr)
    t["score"], thr = S.scores(d, t)
    t["R_hi"] = t["score"] > t["fold_id"].map(thr)
    purge = pd.Timedelta(minutes=15 * I.H)
    for c in ("atr_pct_roll", "btc_atr_rel"):
        cut = {fid: float(d.loc[d["date"] < a - purge, c].median()) for fid, (a, _) in P.windows("nnp").items()}
        t[f"{c}_hi"] = t[c] > t["fold_id"].map(cut)
    t["burst_hi"] = t["dymi_period"] < 14
    return t


def main() -> int:
    if not subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
                          text=True).stdout.strip() or subprocess.run(
            ["git", "status", "--porcelain", "--", str(PREREG)], cwd=zo.STRAT, capture_output=True,
            text=True).stdout.strip():
        raise SystemExit("REFUSED: placebo_prereg.json is not committed and clean")
    t = trades_frame()
    V = {"V1_atr_pct_roll": "atr_pct_roll_hi", "V2_btc_atr_rel": "btc_atr_rel_hi", "V3_burst": "burst_hi"}
    doc, conds = {}, []
    for era in ("early", "late"):
        rng = np.random.default_rng(1)
        e = t[t.era == era].reset_index(drop=True)
        n5 = (e.profit_abs.astype(float) - e.stake_amount.astype(float) * 2 * 5 / 1e4).to_numpy()
        ok = e["score"].notna().to_numpy()
        folds = e.fold_id.to_numpy()
        base = float(n5.sum())
        r_net, r_sims = sized(n5, e["R_hi"].to_numpy(bool), folds, ok, rng)
        res = {"n": int(len(e)), "unscored": int((~ok).sum()), "unsized_net5": round(base, 2),
               "R_sized_net5": round(r_net, 2), "R_random_p": round(float((r_sims >= r_net).mean()), 4)}
        for name, col in V.items():
            vh = e[col].to_numpy(bool)
            v_net, v_sims = sized(n5, vh, folds, ok, rng)
            strata = np.char.add(folds.astype(str), np.where(vh, "_hi", "_lo"))
            s_net, s_sims = sized(n5, e["R_hi"].to_numpy(bool), strata, ok, rng)
            agree = float((e.loc[ok, "R_hi"].to_numpy(bool) == vh[ok]).mean())
            p = float((s_sims >= s_net).mean())
            res[name] = {"V_hi_share": round(float(vh[ok].mean()), 4), "R_V_agreement": round(agree, 4),
                         "V_sized_net5": round(v_net, 2), "V_random_p": round(float((v_sims >= v_net).mean()), 4),
                         "R_minus_V_sized_net5": round(r_net - v_net, 2),
                         "stratified_R_net5": round(s_net, 2), "stratified_R_random_p": round(p, 4)}
            conds.append(s_net > base and p < 0.05)
        doc[era] = res
        print(era, json.dumps(res), flush=True)
    doc["verdict"] = "PASS" if all(conds) else "FAIL"
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("verdict", doc["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
