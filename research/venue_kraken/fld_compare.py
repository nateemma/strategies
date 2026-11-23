"""073 T015: the 059 label screen on Kraken candles vs binance.us, cell by cell (descriptive; no new rule).

Reads research/fld/results/verdict.json (binance.us) and research/fld/results_kraken/verdict.json (Kraken), keeps the
input sets both venues ran, and writes research/venue_kraken/fld_compare.json + fld_compare.md: per (set, label) the
status on each venue, early achievable / break-even / realised, late own AUC / realised, and the status cross-tab.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.fld_compare
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLD = HERE.parents[1] / "research" / "fld"
VENUES = {"binanceus": FLD / "results" / "verdict.json", "kraken": FLD / "results_kraken" / "verdict.json"}


def _v(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _row(c: dict | None) -> dict | None:
    if c is None:
        return None
    return {"status": c.get("status"), "early_pass": bool(c.get("early_pass")), "late": c.get("late"),
            "best": c.get("best"), "achievable": _v(c, "achievable", "value"), "break_even": _v(c, "break_even", "value"),
            "realised_bp": _v(c, "realised", "value"), "realised_ci": _v(c, "realised", "ci"),
            "late_own_auc": _v(c, "late_own_auc", "value"), "late_realised_bp": c.get("late_realised")}


def compare() -> dict:
    cells = {v: {(c["set"], c["label"]): c for c in json.loads(p.read_text())["cells"]} for v, p in VENUES.items()}
    sets = sorted({s for s, _ in cells["kraken"]} & {s for s, _ in cells["binanceus"]})
    keys = sorted(k for k in set(cells["kraken"]) | set(cells["binanceus"]) if k[0] in sets)
    rows = [{"set": s, "label": lab, **{v: _row(cells[v].get((s, lab))) for v in VENUES}} for s, lab in keys]
    st = lambda r, v: (r[v] or {}).get("status", "absent")            # noqa: E731
    xtab = Counter(f"{st(r, 'binanceus')} -> {st(r, 'kraken')}" for r in rows)
    early = lambda r, v: bool((r[v] or {}).get("early_pass"))         # noqa: E731
    conf = lambda r, v: (r[v] or {}).get("late") == "confirm"         # noqa: E731
    doc = {"sets": sets, "n_cells": len(rows), "status_crosstab": dict(sorted(xtab.items())),
           "early_pass": {"both": [f"{r['set']}/{r['label']}" for r in rows if early(r, "binanceus") and early(r, "kraken")],
                          "binanceus_only": [f"{r['set']}/{r['label']}" for r in rows if early(r, "binanceus") and not early(r, "kraken")],
                          "kraken_only": [f"{r['set']}/{r['label']}" for r in rows if early(r, "kraken") and not early(r, "binanceus")]},
           "late_confirm": {v: [f"{r['set']}/{r['label']}" for r in rows if conf(r, v)] for v in VENUES},
           "rows": rows}
    (HERE / "fld_compare.json").write_text(json.dumps(doc, indent=1) + "\n")
    (HERE / "fld_compare.md").write_text(_md(doc))
    return doc


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _md(doc: dict) -> str:
    out = ["# 073 T015: 059 screen, Kraken vs binance.us", "",
           f"Common input sets: {', '.join(doc['sets'])}; {doc['n_cells']} cells. Descriptive only (Principle III).", "",
           "## Status cross-tab (binance.us -> Kraken)", "", "| binance.us -> Kraken | cells |", "|---|---|"]
    out += [f"| {k} | {n} |" for k, n in doc["status_crosstab"].items()]
    for k, title in (("both", "Early pass on both"), ("binanceus_only", "Early pass on binance.us only"),
                     ("kraken_only", "Early pass on Kraken only")):
        out += ["", f"## {title} ({len(doc['early_pass'][k])})", ""] + [f"- {c}" for c in doc["early_pass"][k]]
    out += ["", "## Late confirmed", ""] + [f"- {v}: {', '.join(c) or 'none'}" for v, c in doc["late_confirm"].items()]
    out += ["", "## Cells that pass early on either venue", "",
            "| set | label | bus status | krk status | bus ach | krk ach | BE bus/krk | bus real | krk real | "
            "bus late AUC | krk late AUC | bus late real | krk late real |", "|" + "---|" * 13]
    for r in doc["rows"]:
        b, k = r["binanceus"] or {}, r["kraken"] or {}
        if not (b.get("early_pass") or k.get("early_pass")):
            continue
        out.append(f"| {r['set']} | {r['label']} | {b.get('status', '-')} | {k.get('status', '-')} | "
                   f"{_f(b.get('achievable'))} | {_f(k.get('achievable'))} | {_f(b.get('break_even'))}/{_f(k.get('break_even'))} | "
                   f"{_f(b.get('realised_bp'), 1)} | {_f(k.get('realised_bp'), 1)} | {_f(b.get('late_own_auc'))} | "
                   f"{_f(k.get('late_own_auc'))} | {_f(b.get('late_realised_bp'), 1)} | {_f(k.get('late_realised_bp'), 1)} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    d = compare()
    print(json.dumps({k: d[k] for k in ("sets", "n_cells", "status_crosstab", "late_confirm")}, indent=1))
    print({k: len(v) for k, v in d["early_pass"].items()})
