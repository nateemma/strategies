"""Stacking screen on m1 nets' predictions (research/stack_nets/preregistration.json). CPU, offline.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.stack_nets.screen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
RUNS = STRAT / "research" / "flh" / "runs"
FOLDS = ["f02", "f04", "f06", "f08", "f11", "f14"]
ERAS = {"f04": "early", "f06": "early", "f08": "late", "f11": "late", "f14": "late"}


def _cells() -> list[Path]:
    from research.flh.cells import load_matrix

    m = load_matrix(str(STRAT / "research/flh/matrices/m1.json"))
    hashes = {c.hash() for c in m.cells}
    out = []
    for d in sorted(RUNS.iterdir()):
        if d.name in hashes and all((d / "folds" / f / "pred.parquet").exists() for f in FOLDS):
            out.append(d)
    return out


def _table() -> tuple[pd.DataFrame, list[str]]:
    from research.flh.stack_check import _pair_table
    from research.flh.inputs import Provider

    tabs = [_pair_table(p, [])[0] for p in Provider("NNNC_A_Raw_Open").pairs()]
    cols = _pair_table(Provider("NNNC_A_Raw_Open").pairs()[0], [])[1]
    return pd.concat(tabs, ignore_index=True), cols


def build() -> tuple[pd.DataFrame, list[str], list[str], list[str], list[str]]:
    from research.flh.cells import fold_plan

    D, cols = _table()
    cells = _cells()
    print(f"{len(cells)} cells with all screen folds", flush=True)
    parts = []
    for f in fold_plan(FOLDS):
        ts = pd.Timestamp(f["test_start"], tz="UTC")
        te = pd.Timestamp(f["test_end"], tz="UTC") + pd.Timedelta(days=1)
        g = D[(D.date >= ts) & (D.date < te) & (D.volume > 0) & np.isfinite(D.fwd_ret)][["date", "pair", "fwd_ret"] + cols]
        g = g.set_index(["pair", "date"])
        feats = {}
        for c in cells:
            p = pd.read_parquet(c / "folds" / f["fold_id"] / "pred.parquet")
            p["date"] = pd.to_datetime(p["date"], utc=True)
            p = p.drop_duplicates(["pair", "date"]).set_index(["pair", "date"]).reindex(g.index)
            pb, ph, ps = (p[k].clip(1e-6, 1).to_numpy(np.float32) for k in ("p_buy", "p_hold", "p_sell"))
            am = np.argmax(np.c_[ps, ph, pb], axis=1)
            feats[f"lb__{c.name}"], feats[f"ls__{c.name}"] = np.log(pb / ph), np.log(ps / ph)
            feats[f"db__{c.name}"], feats[f"ds__{c.name}"] = (am == 2).astype(np.float32), (am == 0).astype(np.float32)
            feats[f"pb__{c.name}"], feats[f"pd__{c.name}"] = pb, pb - ps
        g = pd.concat([g, pd.DataFrame(feats, index=g.index)], axis=1).reset_index()
        g["fold"] = f["fold_id"]
        parts.append(g)
    P = pd.concat(parts, ignore_index=True)
    names = [c.name for c in cells]
    nan_rows = P[[f"lb__{n}" for n in names]].isna().any(axis=1)
    print(f"rows {len(P)}, rows missing any cell prediction {int(nan_rows.sum())} (dropped)", flush=True)
    return P[~nan_rows].reset_index(drop=True), cols, names


def _fit_score(fit: pd.DataFrame, cur: pd.DataFrame, X: list[str]) -> np.ndarray:
    sc = StandardScaler().fit(fit[X].to_numpy(float))
    m = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(fit[X].to_numpy(float)), (fit.fwd_ret > 0).astype(int))
    return m.predict_proba(sc.transform(cur[X].to_numpy(float)))[:, 1]


def run() -> dict:
    from research.model_check.core.stats import Days, decile_table, score_ci

    P, cols, names = build()
    arms = {"P": [f"{k}__{n}" for n in names for k in ("lb", "ls")],
            "D": [f"{k}__{n}" for n in names for k in ("db", "ds")], "L": cols}
    S = {a: np.full(len(P), np.nan) for a in ("P", "D", "L", "M", "S")}
    picks = {}
    for i, fid in enumerate(FOLDS[1:], start=1):
        fit, cur = P[P.fold.isin(FOLDS[:i])], P.fold == fid
        for a, X in arms.items():
            S[a][cur.to_numpy()] = _fit_score(fit, P[cur], X)
        S["M"][cur.to_numpy()] = P.loc[cur, [f"pd__{n}" for n in names]].mean(axis=1).to_numpy()
        from sklearn.metrics import roc_auc_score
        y = (fit.fwd_ret > 0).astype(int).to_numpy()
        best = max(names, key=lambda n: roc_auc_score(y, fit[f"pb__{n}"].to_numpy()))
        picks[fid] = best
        S["S"][cur.to_numpy()] = P.loc[cur, f"pb__{best}"].to_numpy()
        print(fid, "done; S pick", best, flush=True)
    res = {"cells": len(names), "s_picks": picks, "eras": {}}
    for era in ("early", "late"):
        m = P.fold.map(ERAS).eq(era).to_numpy()
        g = P[m]
        days, ret = Days.of(g["date"]), g.fwd_ret.to_numpy(float)
        r = {}
        for a in S:
            s = S[a][m]
            r[a] = {"ret_auc": score_ci(days, s, ret, "auc"),
                    "top_decile_net_bp": decile_table(days, s, 1e4 * ret, g.fold.to_numpy(), 10.0)["top_decile_net_bp"]}
        for a, b in (("P", "L"), ("P", "S"), ("P", "D"), ("D", "L"), ("M", "L"), ("S", "L")):
            r[f"{a}_minus_{b}"] = score_ci(days, S[a][m], ret, "auc", against=(S[b][m], 0.0))
        res["eras"][era] = r
    E = res["eras"]
    pl = [E[e]["P_minus_L"] for e in E]
    ps = [E[e]["P_minus_S"] for e in E]
    pdd = [E[e]["P_minus_D"] for e in E]
    res["verdict"] = {
        "stack_adds": "ADDS" if all(x["value"] > 0 and x["ci"][0] > 0 for x in pl) and all(x["value"] > 0 for x in ps)
        else "SUGGESTIVE" if all(x["value"] > 0 for x in pl) else "NO",
        "probabilities_vs_decisions": "PROBABILITIES_BETTER" if all(x["value"] > 0 and x["ci"][0] > 0 for x in pdd)
        else "NOT_SHOWN"}
    (HERE / "result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    fm = lambda x: f"{x['value']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"
    md = [f"# Stacking screen: {len(names)} m1 nets", "", "| arm/diff | early | late |", "|---|---|---|"]
    for a in S:
        md.append(f"| {a} ret AUC | {fm(E['early'][a]['ret_auc'])} | {fm(E['late'][a]['ret_auc'])} |")
        md.append(f"| {a} top-decile net bp | {E['early'][a]['top_decile_net_bp']['value']:+.1f} | "
                  f"{E['late'][a]['top_decile_net_bp']['value']:+.1f} |")
    for k in [k for k in E["early"] if "_minus_" in k]:
        md.append(f"| {k} | {fm(E['early'][k])} | {fm(E['late'][k])} |")
    md += ["", f"Verdict (pre-registered): {res['verdict']}"]
    (HERE / "result.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return res


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
    run()
