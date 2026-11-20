"""059 report (FR-019-020): ranked feasibility table, per-input-set block, the named next lever -> results/summary.md."""
from __future__ import annotations

import json

import numpy as np

from research.fld import runner as R
from research.fld import verdict as V


def _fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write() -> None:
    src = V.FINAL if V.FINAL.exists() else V.EARLY
    v = json.loads(src.read_text())
    t = V.table(v)
    checks = json.loads((R.RESULTS / "checks.json").read_text()) if (R.RESULTS / "checks.json").exists() else {}
    cmp_p = R.RESULTS / "vs_price_only.json"
    cmp_ = json.loads(cmp_p.read_text()) if cmp_p.exists() else {}
    md = ["# 059 forward-label discovery: summary", "",
          f"Source: `{src.name}` ({'late era read' if src == V.FINAL else 'early era only; late unread'}). "
          f"Cells: {len(t)}; statuses: " + ", ".join(f"{k} {n}" for k, n in t["status"].value_counts().items()), ""]
    md += ["## Per input set", "", "| set | base cols | covered folds | beyond volatility | best cell (own AUC lo − break-even) | feasible | Δ own AUC vs price-only |",
           "|---|---|---|---|---|---|---|"]
    for s in R.prereg()["input_sets"]:
        ch = checks.get("input_sets", {}).get(s, {})
        if "excluded" in ch:
            md.append(f"| {s} | - | excluded: {ch['excluded'][:60]} | - | - | - | - |")
            continue
        cov = ch.get("coverage", {})
        ncov = sum(c["covered"] for c in cov.values())
        pj = R.RESULTS / "propose" / f"{s}.json"
        bv = json.loads(pj.read_text())["beyond_volatility"] if pj.exists() else None
        g = t[t["set"] == s]
        best = g.dropna(subset=["margin"]).head(1)
        bs = "-" if best.empty else f"{best['label'].iloc[0]} ({_fmt(best['margin'].iloc[0])})"
        c = cmp_.get(s, {})
        md.append(f"| {s} | {ch.get('base_columns', '-')} | {ncov}/{len(cov)} | {bv} | {bs} | "
                  f"{int((g['status'] == 'feasible').sum())} | {_fmt(c.get('value'))} {c.get('ci', '')} |")
    md += ["", "## Ranked cells (top 40 by early margin)", "",
           "| set | label | status | learner | own AUC [lo] | break-even | p Holm | late own | late BE | late realised |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.dropna(subset=["margin"]).sort_values("margin", ascending=False).head(40).iterrows():
        md.append(f"| {r['set']} | {r['label']} | {r['status']} | {r['best']} | {_fmt(r['own_auc'])} [{_fmt(r['own_lo'])}] | "
                  f"{_fmt(r['break_even'])} | {_fmt(r['p_holm'], 4)} | {_fmt(r['late_own'])} | {_fmt(r['late_be'])} | "
                  f"{_fmt(r['late_realised'], 1)} |")
    feas = t[t["status"] == "feasible"]
    md += ["", "## Next lever", ""]
    if len(feas):
        md.append("Feasible cells exist: hand the top ones to the 058 harness as label x input cells, then arms.")
    elif (t["status"] == "early_pass").any():
        md.append("Early passes exist but the late era is unread: read the late era before naming a lever.")
    else:
        md.append("No label clears its break-even on any input set: the ceiling is the information in the inputs; the "
                  "next lever is new information (see the per-set rows for which sources moved achievable skill).")
    (R.RESULTS / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:30]))
