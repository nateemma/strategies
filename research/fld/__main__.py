"""059 CLI (specs/059-label-discovery/contracts/cli.md). Exit codes: 0 ok, 1 check failed, 2 refused, 5 incomplete.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.fld <command> [...]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")              # FR-021: before numpy / sklearn load (light_mode is too late)

import argparse  # noqa: E402
import json  # noqa: E402
import pickle
import sys
import time

from research.fld import runner as R

R.light_mode()
from research.fld import addendum_repr  # noqa: E402,F401  (addendum 1 input sets)
from research.fld import addendum_xa  # noqa: E402,F401  (addendum 2 input set)


def _sets(arg: str) -> list[str]:
    if arg == "all":
        return list(R.prereg()["input_sets"])
    return arg.split(",")


def _controls_ok() -> bool:
    p = R.RESULTS / "controls.json"
    return p.exists() and json.loads(p.read_text()).get("pass") is True


def _grid():
    from research.fld import labels as L

    return L.grid(R.prereg()["grid"])


def proposed_labels(set_name: str) -> list:
    """research R3 / pre-registration cca.proposed_labels, chosen on the EARLY era only."""
    from research.fld.future import VOL_BLOCK
    from research.fld.propose import Proposed

    out = []
    for run, partial in (("partial", True), ("raw", False)):
        pj = R.RESULTS / "propose" / f"{set_name}.json"
        wp = R.CACHE / "propose" / f"{set_name}__{run}.pkl"
        if not pj.exists() or not wp.exists():
            continue
        res = json.loads(pj.read_text())[run]
        w = pickle.loads(wp.read_bytes())
        for row in res["pairs"]:
            e = row["eras"].get("early", {})
            lo = e.get("strength", {}).get("ci", [0])[0]
            if not (lo and lo > 0):
                continue
            if run == "raw":
                if row["pair"] != 1 or e.get("vol_mass", 1) >= 0.5:
                    continue
            out.append(Proposed(f"cca_{set_name}_{run}_p{row['pair']}", partial, row["pair"], w, res["alignment"]))
        if run == "partial":
            out = out[:4]
    return out


def cmd_build(a) -> int:
    from research.fld import future as FU
    from research.fld import inputs as I

    t0 = time.time()
    tabs = FU.build()
    frames = {p: R.ohlcv(p).iloc[-6000:].reset_index(drop=True) for p in R.pairs()}
    leak = FU.leak_check(frames, R.pairs()[2])
    checks = json.loads((R.RESULTS / "checks.json").read_text()) if (R.RESULTS / "checks.json").exists() else {}
    checks["future"] = {"pass": all(v["pass"] for v in leak.values()), "stats": leak, "pairs": len(tabs)}
    from research.fld import labels as L

    kinds = {}
    for lab in _grid():
        key = (lab.kind, lab.h, lab.params)
        if key not in kinds:
            kinds[key] = L.leak_check(lab, frames, R.pairs()[2])
    checks["label_kinds"] = {f"{k}_h{h}{''.join(f'_{a}{b}' for a, b in p)}": v for (k, h, p), v in kinds.items()}
    checks["future"]["pass"] = checks["future"]["pass"] and all(v["pass"] for v in kinds.values())
    checks.setdefault("input_sets", {})
    for s in _sets(a.sets):
        try:
            cc = I.causal_check(s)
            cov = {f["fold_id"]: I.coverage(s, f) for f in R.folds()}
            checks["input_sets"][s] = {"causal": cc, "coverage": cov, "base_columns": len(I.columns_of(s))}
        except Exception as e:                        # an unbuildable set is excluded with its reason (FR-006)
            checks["input_sets"][s] = {"excluded": f"{type(e).__name__}: {e}"}
        print(f"   build {s}: {json.dumps(checks['input_sets'][s], default=str)[:300]}", flush=True)
    R.write_json(R.RESULTS / "checks.json", checks)
    print(f"future statistics leak check: {'PASS' if checks['future']['pass'] else 'FAIL'} ({time.time() - t0:.0f} s)")
    bad = [s for s, v in checks["input_sets"].items() if "causal" in v and not v["causal"]["pass"]]
    return 0 if checks["future"]["pass"] and not bad else 1


def cmd_controls(a) -> int:
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from research.fld import design as DZ
    from research.fld import oracle as O
    from research.fld import propose as P

    pos, _ = P.propose("aro24", partial=False, planted_col="mkt_rel_16")
    pos_ok = any(r["above_chance_both"] and "mkt_rel_16" in list(r["eras"]["early"]["loadings_top5"])[:3]
                 for r in pos["pairs"])
    nul, _ = P.propose("aro24", partial=False, null=True)
    nul_ok = not any(r["above_chance_both"] for r in nul["pairs"])
    lab = next(l for l in _grid() if l.name == "dir_vs_k1.0_h48_all")
    F = DZ.future()
    ys = []
    for f in [f for f in R.folds() if f["era"] == "early"]:
        _, te = DZ.masks(f, F, 96, 1)
        for p in F:
            y = lab.for_fold(f["fold_id"], F[p])[te[p]]
            ys.append((y[y >= 0] == 2).astype(float))
    y = np.concatenate(ys)
    rng = np.random.default_rng(0)
    cal = {str(lv): round(float(roc_auc_score(y, O.degraded(y, lv, rng))), 4) for lv in R.prereg()["oracle"]["auc_grid"][:-1]}
    cal_ok = all(abs(v - float(k)) <= 0.005 for k, v in cal.items())
    out = {"cca_positive": {"pass": pos_ok, "pairs": pos["pairs"]}, "cca_null": {"pass": nul_ok, "pairs": nul["pairs"]},
           "oracle_calibration": {"pass": cal_ok, "auc": cal, "n": int(len(y))}, "pass": bool(pos_ok and nul_ok and cal_ok)}
    R.write_json(R.RESULTS / "controls.json", out)
    print(f"controls: positive {pos_ok}, null {nul_ok}, oracle calibration {cal_ok}")
    return 0 if out["pass"] else 1


def cmd_propose(a) -> int:
    from research.fld import propose as P

    if not _controls_ok():
        print("refused: controls not passed (research.fld controls)"); return 2
    for s in _sets(a.set):
        t0 = time.time()
        res = {}
        for run, partial in (("raw", False), ("partial", True)):
            r, w = P.propose(s, partial)
            res[run] = r
            wp = R.CACHE / "propose" / f"{s}__{run}.pkl"
            wp.parent.mkdir(parents=True, exist_ok=True)
            wp.write_bytes(pickle.dumps(w))
        res["beyond_volatility"] = any(r["above_chance_both"] for r in res["partial"]["pairs"])
        res["seconds"] = round(time.time() - t0, 1)
        R.write_json(R.RESULTS / "propose" / f"{s}.json", res)
        print(f"propose {s}: beyond volatility = {res['beyond_volatility']} ({res['seconds']} s)")
    return 0


def cmd_skill(a) -> int:
    from research.fld import skill as S
    from research.fld import verdict as V

    if not _controls_ok():
        print("refused: controls not passed"); return 2
    if a.era == "late" and not (V.EARLY.exists() and V._committed(V.EARLY)):
        print("refused: results/verdict_early.json must be committed before the late era is read"); return 2
    for s in _sets(a.sets):
        if not R.memory_ok():
            print("refused: free memory below the floor"); return 2
        labs = _grid() + proposed_labels(s)
        if a.labels:
            labs = [l for l in labs if l.name in a.labels.split(",")]
        S.run(s, labs, a.era)
    return 0


def cmd_oracle(a) -> int:
    from research.fld import oracle as O

    if not _controls_ok():
        print("refused: controls not passed"); return 2
    labs = _grid()
    for s in R.prereg()["input_sets"]:
        labs += proposed_labels(s)
    if a.labels:
        labs = [l for l in labs if l.name in a.labels.split(",")]
    return O.run(labs, a.era)


def cmd_verdict(a) -> int:
    from research.fld import verdict as V

    if a.era == "early":
        choice = {s: [l.name for l in proposed_labels(s)] for s in R.prereg()["input_sets"]}
        v = V.early(choice)
        print(f"early: {v['n_scored']} cells scored, {v['n_early_pass']} pass after Holm -> commit {V.EARLY}")
        return 0
    try:
        v = V.late()
    except SystemExit:
        print("refused: verdict_early.json is not committed"); return 2
    n = sum(c["status"] == "feasible" for c in v["cells"])
    print(f"late: {n} feasible")
    return 0


def cmd_compare(a) -> int:
    """FR-019: refit price-only inputs on the bars a partly covered set covers, then the paired differences."""
    from research.fld import inputs as I
    from research.fld import skill as S
    from research.fld import verdict as V

    if not _controls_ok():
        print("refused: controls not passed"); return 2
    if a.ref:                                        # addendum 1: paired vs a named reference on identical bars
        out = V.vs_price_only(a.era, ref=a.ref, sets=_sets(a.sets), out_path=R.RESULTS / f"vs_{a.ref}_{a.era}.json")
        for s, v in out.items():
            print(f"vs {a.ref} {s}: direction {v.get('direction')} volatility {v.get('volatility')}")
        return 0
    for s in R.prereg()["input_sets"]:
        if s == "aro24":
            continue
        cov = [I.coverage(s, f) for f in R.folds() if f["era"] == a.era]
        if any(c["covered"] for c in cov) and not all(c["train_share"] > 0.99 and c["test_share"] > 0.99 for c in cov):
            S.run("aro24", _grid() + [], a.era, mask_set=s)
    out = V.vs_price_only(a.era)
    for s, v in out.items():
        print(f"vs price-only {s}: direction {v.get('direction')} volatility {v.get('volatility')}")
    return 0


def cmd_report(a) -> int:
    from research.fld import report as RP

    RP.write()
    return 0


def cmd_status(a) -> int:
    grid = _grid()
    for era in ("early", "late"):
        for s in R.prereg()["input_sets"]:
            d = R.RESULTS / "skill" / era / s
            n = len(list(d.glob("*.json"))) if d.exists() else 0
            print(f"{era:5s} {s:10s} {n}/{len(grid) + len(proposed_labels(s))} cells")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="research.fld")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--sets", default="aro24")
    sub.add_parser("controls")
    p = sub.add_parser("propose"); p.add_argument("--set", default="aro24")
    s = sub.add_parser("skill"); s.add_argument("--era", choices=("early", "late"), required=True)
    s.add_argument("--sets", default="aro24"); s.add_argument("--labels", default="")
    o = sub.add_parser("oracle"); o.add_argument("--era", choices=("early", "late"), required=True)
    o.add_argument("--labels", default="")
    v = sub.add_parser("verdict"); v.add_argument("--era", choices=("early", "late"), required=True)
    c = sub.add_parser("compare"); c.add_argument("--era", choices=("early", "late"), default="early")
    c.add_argument("--ref", default=""); c.add_argument("--sets", default="")
    sub.add_parser("report")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    return {"build": cmd_build, "controls": cmd_controls, "propose": cmd_propose, "skill": cmd_skill,
            "oracle": cmd_oracle, "verdict": cmd_verdict, "compare": cmd_compare, "report": cmd_report, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
