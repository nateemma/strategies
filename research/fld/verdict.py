"""059 verdict (FR-018-020, research R7): early test vs break-even under Holm, late confirmation, ranked map and
summary. Nothing is adopted."""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd

from research.fld import runner as R

EARLY = R.RESULTS / "verdict_early.json"
FINAL = R.RESULTS / "verdict.json"


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def _skill(era: str) -> dict:
    out = {}
    for f in (R.RESULTS / "skill" / era).glob("*/*.json"):
        if "@" in f.parent.name:                     # paired price-only refits (vs_price_only), not cells
            continue
        r = json.loads(f.read_text())
        out[(f.parent.name, f.stem)] = r
    return out


def _oracle(era: str) -> dict:
    return {f.stem: json.loads(f.read_text()) for f in (R.RESULTS / "oracle" / era).glob("*.json")}


def _family(set_name: str, r: dict) -> str:
    """Holm family: amendment 4's count-covered sets and addendum 1's representation sets are tested apart from the
    committed main family."""
    from research.fld.addendum_repr import ADDENDUM_SETS
    from research.fld.addendum_xa import ADDENDUM2_SETS

    if set_name in ADDENDUM_SETS:
        return "addendum1"
    if set_name in ADDENDUM2_SETS:
        return "addendum2"
    return "count" if r.get("coverage_rule") == "count" else "main"


def cell_status(sk: dict, orc: dict | None) -> str | None:
    if sk.get("status") == "not_covered":
        return "not_covered"
    if orc is None:
        return "incomplete"
    if orc["status"] in ("no_ceiling", "insufficient_events"):
        return orc["status"]
    return None


def early(proposed_choice: dict | None = None) -> dict:
    sk, orc = _skill("early"), _oracle("early")
    cells, scored = [], []
    for (s, lab), r in sorted(sk.items()):
        o = orc.get(lab)
        st = cell_status(r, o)
        c = {"set": s, "label": lab, "status": st}
        if st is None:
            best = max(r["learners"], key=lambda k: np.nan_to_num(r["learners"][k]["own_auc"]["value"], nan=-1))
            be = o["break_even_auc"]["value"]
            draws = np.load(R.RESULTS / "skill" / "early" / s / f"{lab}__{best}__draws.npy")
            draws = draws[np.isfinite(draws)]
            p = float(np.mean(draws - be <= 0)) if len(draws) and be is not None else 1.0
            L = r["learners"][best]
            real = L.get("top_decile_net_bp") or L.get("width_filter_bp") or {}
            c.update(best=best, achievable=L["own_auc"], break_even=o["break_even_auc"],
                     random_value_bp=o["random_value_bp"], p=p, realised=real,
                     family=_family(s, r))
            scored.append(c)
        cells.append(c)
    fam = {k: [c for c in scored if c["family"] == k] for k in ("main", "count", "addendum1", "addendum2")}   # separate Holm
    for group in fam.values():
        for c, a in zip(group, holm([c["p"] for c in group]) if group else []):
            c["p_holm"] = a
            lo = (c["realised"].get("ci") or [float("nan")])[0]
            c["early_pass"] = bool(a < 0.05 and np.isfinite(lo) and lo > 0)       # amendment 3
            c["status"] = "early_pass" if c["early_pass"] else "not_feasible"
    out = {"cells": cells, "n_scored": len(fam["main"]),
           "n_early_pass": sum(c.get("early_pass", False) for c in fam["main"]),
           "count_family": {"n_scored": len(fam["count"]),
                            "n_early_pass": sum(c.get("early_pass", False) for c in fam["count"]),
                            "sets": sorted({c["set"] for c in fam["count"]})},
           "addendum1_family": {"n_scored": len(fam["addendum1"]),
                                "n_early_pass": sum(c.get("early_pass", False) for c in fam["addendum1"]),
                                "sets": sorted({c["set"] for c in fam["addendum1"]})},
           "addendum2_family": {"n_scored": len(fam["addendum2"]),
                                "n_early_pass": sum(c.get("early_pass", False) for c in fam["addendum2"]),
                                "sets": sorted({c["set"] for c in fam["addendum2"]})},
           "proposed_label_choice": proposed_choice or {}}
    R.write_json(EARLY, out)
    return out


def _committed(p) -> bool:
    rel = str(p.relative_to(R.STRAT))
    ls = subprocess.run(["git", "-C", str(R.STRAT), "ls-files", "--error-unmatch", rel], capture_output=True)
    dif = subprocess.run(["git", "-C", str(R.STRAT), "diff", "--quiet", "HEAD", "--", rel])
    return ls.returncode == 0 and dif.returncode == 0


def late() -> dict:
    if not EARLY.exists() or not _committed(EARLY):
        raise SystemExit(2)
    ev = json.loads(EARLY.read_text())
    sk, orc = _skill("late"), _oracle("late")
    for c in ev["cells"]:
        if c.get("status") != "early_pass":
            continue
        r, o = sk.get((c["set"], c["label"])), orc.get(c["label"])
        if r is None or o is None or r.get("status") != "ok":
            c["late"] = "unread"
            c["status"] = "incomplete"
            continue
        L = r["learners"][c["best"]]
        be = o["break_even_auc"]["value"]
        real = (L.get("top_decile_net_bp") or L.get("width_filter_bp") or {}).get("value")
        lo = ((L.get("top_decile_net_bp") or L.get("width_filter_bp") or {}).get("ci") or [float("nan")])[0]
        ok = (o["status"] == "ok" and be is not None and L["own_auc"]["value"] >= be and real is not None
              and np.isfinite(lo) and lo > 0)                                  # amendment 3: realised CI > 0
        c.update(late_own_auc=L["own_auc"], late_break_even=o["break_even_auc"], late_realised=real,
                 late="confirm" if ok else "fail", status="feasible" if ok else "not_feasible")
    R.write_json(FINAL, ev)
    return ev


def table(v: dict) -> pd.DataFrame:
    rows = []
    for c in v["cells"]:
        a = c.get("achievable", {})
        rows.append({"set": c["set"], "label": c["label"], "status": c["status"], "best": c.get("best"),
                     "own_auc": a.get("value"), "own_lo": (a.get("ci") or [None])[0],
                     "break_even": (c.get("break_even") or {}).get("value"), "p_holm": c.get("p_holm"),
                     "late_own": (c.get("late_own_auc") or {}).get("value"), "late_be": (c.get("late_break_even") or {}).get("value"),
                     "late_realised": c.get("late_realised")})
    t = pd.DataFrame(rows)
    if len(t):
        t["margin"] = t["own_lo"] - t["break_even"]
        t = t.sort_values(["status", "margin"], ascending=[True, False])
    return t


def vs_price_only(era: str = "early", ref: str = "aro24", sets: list[str] | None = None, out_path=None) -> dict:
    """FR-019: per input set, the paired difference in the tree's own AUC vs price-only inputs on identical bars,
    averaged over labels of each type (direction / volatility), with the CI of the averaged paired draws."""
    from research.model_check.core.stats import ci

    base = R.RESULTS / "skill" / era
    out = {}
    for sdir in sorted(base.glob("*")):
        s = sdir.name
        if s == ref or "@" in s or (sets and s not in sets):
            continue
        rdir = base / f"{ref}@{s}" if (base / f"{ref}@{s}").exists() else base / ref
        by_type = {}
        for f in sdir.glob("*.json"):
            g = rdir / f.name
            if not g.exists():
                continue
            a, b = json.loads(f.read_text()), json.loads(g.read_text())
            if a.get("status") != "ok" or b.get("status") != "ok":
                continue
            da = np.load(sdir / f"{f.stem}__tree__draws.npy")
            db = np.load(rdir / f"{f.stem}__tree__draws.npy")
            if len(da) != len(db) or a["learners"]["tree"]["own_auc"]["n_bars"] != b["learners"]["tree"]["own_auc"]["n_bars"]:
                continue                               # not the same bars: no paired difference
            point = a["learners"]["tree"]["own_auc"]["value"] - b["learners"]["tree"]["own_auc"]["value"]
            by_type.setdefault(a["type"], []).append((point, da - db))
        out[s] = {"reference": rdir.name, **{t: {"labels": len(v), "value": round(float(np.mean([p for p, _ in v])), 5),
                                                  "ci": ci(np.nanmean(np.vstack([d for _, d in v]), axis=0))}
                                              for t, v in by_type.items()}}
        out[s]["value"] = out[s].get("direction", {}).get("value")
        out[s]["ci"] = out[s].get("direction", {}).get("ci", "")
    R.write_json(R.RESULTS / "vs_price_only.json" if out_path is None else out_path, out)
    return out
