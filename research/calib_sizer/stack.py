"""Kraken candidate stack, part A (preregistration_stack.json): plans, instrument check, tiered verdict.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.calib_sizer.stack <plans|check|verdict>
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

from research.calib_sizer.veto_arm import FOLDS, FOLDS_DIR, HERE, _peak, _trades

STACK, STACK_CLS = "krk_cs_vetor_all3k_bw", "NNNC_CS_VETOR_ALL3K_KRK"
C1, C0 = "krk_cs_aro_all3k_bw", "krk_cs_aro_bw"
PLACEBOS = {f"krk_cs_vpra{k}_bw": f"NNNC_CS_VPRA{k}_KRK" for k in range(1, 11)}
ERAS = ("early", "late")


def plans() -> int:
    from research.model_check.adapters.nnnc import NNNCAdapter

    src = json.loads((FOLDS_DIR / f"plan_{C1}.json").read_text())
    ad = NNNCAdapter()
    ad.ensure_fold_classes(src)
    for tag, cls in {STACK: STACK_CLS, **PLACEBOS}.items():
        p = copy.deepcopy(src)
        p.update(run_id=tag, base_strategy=cls, derived_from=C1)
        for f in p["folds"]:
            f.update(strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{tag}_{f['fold_id']}", status="planned")
        (FOLDS_DIR / f"plan_{tag}.json").write_text(json.dumps(p, indent=2) + "\n")
        ad.ensure_fold_classes(p)
        for fa, fs in zip(p["folds"], src["folds"], strict=True):
            if ad.model_key(p, fa) != ad.model_key(src, fs):
                raise SystemExit(f"REFUSED: {tag} {fa['fold_id']} model key differs from {C1}")
    print("plans written; model keys equal to", C1, "on every fold")
    return 0


def check() -> int:
    from research.venue_kraken.books import _datadir_ok

    c = _trades(C1)
    key = lambda t: set(zip(t.pair, t.open_date.astype(str)))
    out = {"books": {}}
    for tag in (STACK, *PLACEBOS):
        a = _trades(tag)
        r = {"datadir_verified": _datadir_ok(tag, FOLDS), "trades": int(len(a)), "comparator_trades": int(len(c)),
             "zero_trade_folds": sorted(set(FOLDS) - set(a.fold_id.unique())),
             "f00_equal_comparator": key(a[a.fold_id == "f00"]) == key(c[c.fold_id == "f00"])}
        r["pass"] = bool(r["datadir_verified"] and not r["zero_trade_folds"] and r["f00_equal_comparator"])
        out["books"][tag] = r
        print(tag, json.dumps(r))
    rem = lambda t, e: 1 - (t.era == e).sum() / (c.era == e).sum()
    s = _trades(STACK)
    sm = {}
    for e in ERAS:
        pm = float(np.mean([rem(_trades(p), e) for p in PLACEBOS]))
        sm[e] = {"stack_removed": round(float(rem(s, e)), 4), "placebo_mean_removed": round(pm, 4),
                 "ratio": round(pm / float(rem(s, e)), 3)}
    out["share_match"] = sm
    out["pass"] = bool(all(b["pass"] for b in out["books"].values()) and all(0.5 <= v["ratio"] <= 1.5 for v in sm.values()))
    print("share match", json.dumps(sm), "\ninstrument", "PASS" if out["pass"] else "FAIL")
    (HERE / "stack_instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


def verdict() -> int:
    from research.venue_kraken.tiers import read_book

    if not json.loads((HERE / "stack_instrument.json").read_text())["pass"]:
        print("INCONCLUSIVE: instrument failed; no P&L read")
        return 1
    k = "pct_per_year_taker"
    tags = (C0, C1, STACK, *PLACEBOS)
    T = {t: _trades(t) for t in tags}
    peak = {t: _peak(T[t]) for t in tags}
    at_peak, at_10k = {}, {}
    for t in tags:
        b10 = read_book(T[t], 10000.0)
        at_10k[t] = {e: b10[e][k] for e in ERAS}
        w = peak[t] / 0.99
        at_peak[t] = {e: round(b10[e][k] * 10000.0 / w, 2) for e in ERAS}
    g1 = {t: {e: round(at_peak[t][e] - at_peak[C1][e], 2) for e in ERAS} for t in (STACK, *PLACEBOS)}
    beats = {e: int(sum(g1[STACK][e] > g1[p][e] for p in PLACEBOS)) for e in ERAS}
    S = at_peak[STACK]
    better = all(S[e] > at_peak[C1][e] and S[e] > at_peak[C0][e] for e in ERAS)
    kept = better and max(beats.values()) >= 6
    strong = kept and all(v == 10 for v in beats.values())
    out = {"tier": "KEPT_STRONG" if strong else "KEPT" if kept else "DROPPED",
           "at_peak": at_peak, "at_10k_wallet": at_10k, "peak": peak,
           "gain_vs_C1": g1[STACK], "gain_vs_C0": {e: round(S[e] - at_peak[C0][e], 2) for e in ERAS},
           "placebos_beaten_of_10": beats, "placebo_gains_vs_C1": {e: sorted(g1[p][e] for p in PLACEBOS) for e in ERAS},
           "trades": {t: {e: int((T[t].era == e).sum()) for e in ERAS} for t in tags},
           "worthwhile_both_halves": bool(all(S[e] > 10 for e in ERAS))}
    (HERE / "stack_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["tier"], json.dumps({x: out[x] for x in ("gain_vs_C1", "gain_vs_C0", "placebos_beaten_of_10",
                                                        "placebo_gains_vs_C1", "peak", "trades")}))
    print("at_peak", json.dumps(at_peak))
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "evaluation"), str(HERE.parents[1] / "NNNC")]
    raise SystemExit({"plans": plans, "check": check, "verdict": verdict}[sys.argv[1]]())
