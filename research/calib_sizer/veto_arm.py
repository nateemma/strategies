"""calib_sizer veto arm (preregistration_veto_arm.json): cuts, plans, instrument check, verdict.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.calib_sizer.veto_arm <cuts|plans|check|verdict>
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
FOLDS_DIR = STRAT / "evaluation" / "folds"
FOLDS = [f"f{i:02d}" for i in range(15)]
EARLY = FOLDS[:8]
COMP, ARM, ARM_CLS = "krk_cs_aro_bw", "krk_cs_veto_bw", "NNNC_CS_VETO_KRK"
PLACEBOS = {f"krk_cs_vpl{k}_bw": f"NNNC_CS_VPL{k}_KRK" for k in range(1, 6)}
RUNS, RUNARM, SUFFIX = False, False, ""                         # amendment 1 (--runs): the 10 run-level placebos
WALLET = 10000.0
CUTS_JSON = HERE / "veto_cuts.json"


def _zero_cross(iso: IsotonicRegression):
    """score where the interpolated increasing curve first reaches 0; None = never below 0; inf = always below"""
    x, y = iso.X_thresholds_, iso.y_thresholds_
    if y[0] >= 0:
        return None
    j = int(np.argmax(y >= 0)) if (y >= 0).any() else -1
    if j < 0:
        return float("inf")
    return float(x[j - 1] + (0 - y[j - 1]) * (x[j] - x[j - 1]) / (y[j] - y[j - 1]))


def cuts() -> int:
    from research.calib_sizer.replay import book, weights

    t = book("krk")
    ref = weights(t, "veto", "tree")                       # replay's own veto weights (instrument)
    out, mask = {}, np.zeros(len(t), dtype=bool)
    for i, fid in enumerate(FOLDS):
        cur = (t.fold_id == fid).to_numpy()
        if i == 0:
            out[fid] = {"cut": None, "share": 0.0, "fit_trades": 0}
            continue
        P = t[t.fold_id.isin(FOLDS[:i])]
        ok = ~P.tree.isna()
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(P.tree[ok], P.r[ok])
        c = _zero_cross(iso)
        s = t.tree.to_numpy(float)[cur]
        v = ~np.isnan(s) & (s < c) if c is not None else np.zeros(len(s), dtype=bool)
        mask[cur] = v
        out[fid] = {"cut": c, "share": round(float(v.mean()), 4), "fit_trades": int(ok.sum()), "trades": int(cur.sum())}
    agree = float(((ref == 0) == mask).mean())
    print(json.dumps(out, indent=1), "\nagreement with replay veto_tree:", agree)
    if agree != 1.0:
        raise SystemExit("REFUSED: cut mask != replay veto weights")
    CUTS_JSON.write_text(json.dumps({"folds": out, "agreement_with_replay": agree}, indent=1) + "\n")
    cut_s = "{\n" + "".join(f"    {f!r}: {out[f]['cut']!r},\n" for f in FOLDS) + "}"
    sh_s = "{\n" + "".join(f"    {f!r}: {out[f]['share']!r},\n" for f in FOLDS) + "}"
    (STRAT / "NNNC" / "NNNC_CS_VETO_KRK_CUTS.py").write_text(
        '"""calib_sizer veto arm cuts (research/calib_sizer/veto_arm.py cuts; GENERATED from veto_cuts.json): fold id ->\n'
        "tree-score cut (veto iff score < cut; None = no veto) and the real veto's share of krk_cs_aro_bw's trades\n"
        '(the placebos\' veto probability)."""\n'
        f"VETO_CUTS = {cut_s}\nVETO_SHARE = {sh_s}\n")
    return 0


def plans() -> int:
    from research.model_check.adapters.nnnc import NNNCAdapter

    src = json.loads((FOLDS_DIR / f"plan_{COMP}.json").read_text())
    ad = NNNCAdapter()
    todo = {ARM: ARM_CLS} if RUNARM else PLACEBOS if RUNS else {ARM: ARM_CLS, **PLACEBOS}
    for tag, cls in todo.items():
        p = copy.deepcopy(src)
        p.update(run_id=tag, base_strategy=cls, derived_from=COMP)
        for f in p["folds"]:
            f.update(strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{tag}_{f['fold_id']}", status="planned")
        (FOLDS_DIR / f"plan_{tag}.json").write_text(json.dumps(p, indent=2) + "\n")
        ad.ensure_fold_classes(p)
        ad.ensure_fold_classes(src)
        for fa, fs in zip(p["folds"], src["folds"], strict=True):
            if ad.model_key(p, fa) != ad.model_key(src, fs):
                raise SystemExit(f"REFUSED: {tag} {fa['fold_id']} model key differs from {COMP}")
    print("plans written; model keys equal to", COMP, "on every fold")
    return 0


def _trades(tag):
    from research.wfilter.judge import trades

    t = trades(tag).reset_index(drop=True)
    t["era"] = np.where(t.fold_id.isin(EARLY), "early", "late")
    return t


def check() -> int:
    from research.venue_kraken.books import _datadir_ok
    from research.venue_kraken.tree import _tree_scores

    from NNNC_CS_VETO_KRK_CUTS import VETO_CUTS

    cj = json.loads(CUTS_JSON.read_text())
    c = _trades(COMP)
    key = lambda t: set(zip(t.pair, t.open_date.astype(str)))
    all_veto = [f for f in FOLDS if VETO_CUTS[f] == float("inf")]
    out = {"cuts_match_json": all(VETO_CUTS[f] == cj["folds"][f]["cut"] for f in FOLDS),
           "agreement_with_replay": cj["agreement_with_replay"], "books": {}}
    for tag in (ARM, *PLACEBOS):
        a = _trades(tag)
        r = {"datadir_verified": _datadir_ok(tag, FOLDS), "trades": int(len(a)), "comparator_trades": int(len(c)),
             "zero_trade_folds": sorted(set(FOLDS) - set(a.fold_id.unique())),
             "f00_equal_comparator": key(a[a.fold_id == "f00"]) == key(c[c.fold_id == "f00"])}
        sig = pd.to_datetime(a.open_date, utc=True) - pd.Timedelta(minutes=15)
        score = np.full(len(a), np.nan)
        for fid, g in a.groupby("fold_id"):
            score[g.index] = _tree_scores(fid).reindex(pd.MultiIndex.from_arrays([g.pair, sig[g.index]])).to_numpy(float)
        if tag == ARM and not RUNARM:
            cut = np.array([np.nan if VETO_CUTS[f] is None else VETO_CUTS[f] for f in a.fold_id], dtype=float)
            ok = np.isnan(score) | np.isnan(cut) | (score >= cut)
            r["entries_not_vetoed"] = round(float(ok.mean()), 4)
        r["pass"] = bool(r["datadir_verified"] and set(r["zero_trade_folds"]) <= set(all_veto)
                         and r["f00_equal_comparator"] and r.get("entries_not_vetoed", 1.0) >= 0.99)
        out["books"][tag] = r
        print(tag, json.dumps(r))
    out["pass"] = bool(out["cuts_match_json"] and all(b["pass"] for b in out["books"].values()))
    if RUNS:
        rem = lambda t, e: 1 - (t.era == e).sum() / (c.era == e).sum()
        a = _trades(ARM)
        sm = {}
        for e in ("early", "late"):
            pm = float(np.mean([rem(_trades(p), e) for p in PLACEBOS]))
            sm[e] = {"arm_removed": round(float(rem(a, e)), 4), "placebo_mean_removed": round(pm, 4),
                     "ratio": round(pm / float(rem(a, e)), 3)}
        out["share_match"] = sm
        out["pass"] = bool(out["pass"] and all(0.5 <= v["ratio"] <= 1.5 for v in sm.values()))
        print("share match", json.dumps(sm))
    (HERE / f"veto_instrument{SUFFIX}.json").write_text(json.dumps(out, indent=1) + "\n")
    print("instrument", "PASS" if out["pass"] else "FAIL")
    return 0 if out["pass"] else 1


def _peak(t):
    ev = pd.concat([pd.Series(-t.stake_amount.astype(float).to_numpy(), index=pd.to_datetime(t.close_date, utc=True)),
                    pd.Series(t.stake_amount.astype(float).to_numpy(), index=pd.to_datetime(t.open_date, utc=True))])
    return round(float(ev.sort_index(kind="stable").cumsum().max()), 0)   # exits first at equal timestamps


def verdict() -> int:
    from research.venue_kraken.tiers import read_book

    ins = json.loads((HERE / f"veto_instrument{SUFFIX}.json").read_text())
    if not ins["pass"]:
        (HERE / f"veto_verdict{SUFFIX}.json").write_text(json.dumps({"decision": "INCONCLUSIVE"}, indent=1) + "\n")
        print("INCONCLUSIVE: instrument failed; no P&L read")
        return 1
    k = "pct_per_year_taker"
    books = {tag: read_book(_trades(tag), WALLET) for tag in (COMP, ARM, *PLACEBOS)}
    pct = {tag: {e: b[e][k] for e in ("early", "late")} for tag, b in books.items()}
    gain = {tag: {e: round(pct[tag][e] - pct[COMP][e], 2) for e in ("early", "late")} for tag in pct if tag != COMP}
    beats = {e: all(gain[ARM][e] > gain[p][e] for p in PLACEBOS) for e in ("early", "late")}
    ok = gain[ARM]["early"] > 0 and gain[ARM]["late"] > 0 and pct[ARM]["late"] > 0 and all(beats.values())
    cj = json.loads(CUTS_JSON.read_text())["folds"]
    a, c = _trades(ARM), _trades(COMP)
    per_fold = {}
    for f in FOLDS:
        ka = set(zip(a[a.fold_id == f].pair, a[a.fold_id == f].open_date.astype(str)))
        kc = set(zip(c[c.fold_id == f].pair, c[c.fold_id == f].open_date.astype(str)))
        per_fold[f] = {"cut": cj[f]["cut"], "q": cj[f]["share"], "arm": len(ka), "comparator": len(kc),
                       "comparator_only": len(kc - ka), "arm_only": len(ka - kc)}
    out = {"decision": "PASS (PROVISIONAL)" if ok else "FAIL", "pct_per_year_taker": pct, "gain_vs_comparator": gain,
           "arm_beats_all_placebos": beats, "worthwhile_both_halves": bool(all(pct[ARM][e] > 10 for e in pct[ARM])),
           "peak_deployed_capital": {tag: _peak(_trades(tag)) for tag in (COMP, ARM)},
           "trades": {tag: {e: books[tag][e]["trades"] for e in ("early", "late")} for tag in books},
           "per_fold": per_fold, "books": books}
    if RUNS:
        out["placebo_gains_sorted"] = {e: sorted(gain[p][e] for p in PLACEBOS) for e in ("early", "late")}
    (HERE / f"veto_verdict{SUFFIX}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["decision"], json.dumps({k2: out[k2] for k2 in ("pct_per_year_taker", "gain_vs_comparator",
                                                              "arm_beats_all_placebos", "peak_deployed_capital", "trades")}))
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
    if "--runs" in sys.argv:
        RUNS, SUFFIX = True, "_runs"
        PLACEBOS = {f"krk_cs_vpr{k}_bw": f"NNNC_CS_VPR{k}_KRK" for k in range(1, 11)}
    if "--runarm" in sys.argv:                   # amendment 2: run-level arm vs the run placebos
        RUNS, RUNARM, SUFFIX = True, True, "_runarm"
        ARM, ARM_CLS = "krk_cs_vetor_bw", "NNNC_CS_VETOR_KRK"
        PLACEBOS = {f"krk_cs_vpr{k}_bw": f"NNNC_CS_VPR{k}_KRK" for k in range(1, 11)}
    raise SystemExit({"cuts": cuts, "plans": plans, "check": check, "verdict": verdict}[sys.argv[1]]())
