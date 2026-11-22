"""073 Phase B readings (preregistration_phaseB.json).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.native b1 | b2select | b2confirm
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EARLY = [f"f{i:02d}" for i in range(8)]
LATE = [f"f{i:02d}" for i in range(8, 15)]


def _pct(rid: str, folds, wallet=10000) -> dict:
    from research.venue_kraken.retune import _trades
    from research.venue_kraken.tiers import YEARS, with_tiers

    t = with_tiers(_trades(rid, folds))
    out = {"trades": int(len(t))}
    for era, g in t.groupby("era"):
        for k in ("taker", "maker"):
            out[f"{era}_{k}"] = round(100 * float(g[f"net_{k}"].sum()) / wallet / YEARS[era], 2)
    return out


def b1() -> int:
    allf = EARLY + LATE
    doc = {}
    for book, (nat, frozen, ctl) in {"cs_aro": ("kn_cs_aro", "krk_cs_aro", "bus_cs_aro"),
                                     "cs_aro_all3k": ("kn_cs_aro_all3k", "krk_cs_aro_all3k", "bus_cs_aro_all3k")}.items():
        r = {"native": _pct(nat, allf), "frozen": _pct(frozen, allf), "binanceus_control_at_kraken_tiers": _pct(ctl, allf)}
        n, f = r["native"], r["frozen"]
        r["NATIVE_HELPS"] = all(n[f"{e}_taker"] > f[f"{e}_taker"] for e in ("early", "late"))
        r["bar_taker"] = all(n[f"{e}_taker"] > 10 for e in ("early", "late"))
        r["bar_maker_if_filled"] = all(n[f"{e}_maker"] > 10 for e in ("early", "late"))
        doc[book] = r
    (HERE / "verdict_native.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


ARMS_B2 = {"0.02": "kn_cs_aro", "0.03": "kn_cs_aro_g03", "0.04": "kn_cs_aro_g04"}


def b2select() -> int:
    rows = {g: _pct(r, EARLY)["early_taker"] for g, r in ARMS_B2.items()}
    best = max(rows, key=rows.get)
    doc = {"space": "B2 label threshold", "early_pct_per_year_taker": rows, "selected": best,
           "replaces_current": rows[best] > rows["0.02"]}
    (HERE / "native_b2_selection.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc))
    return 0


def b2confirm() -> int:
    sel = json.loads((HERE / "native_b2_selection.json").read_text())
    rows = {g: _pct(r, LATE)["late_taker"] for g, r in ARMS_B2.items()}
    b = sel["selected"]
    doc = sel | {"late_pct_per_year_taker": rows,
                 "confirmed": bool(sel["replaces_current"] and rows[b] > 0 and rows[b] > rows["0.02"])}
    (HERE / "native_b2_verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "evaluation"), str(HERE.parents[1] / "NNNC")]
    sys.exit({"b1": b1, "b2select": b2select, "b2confirm": b2confirm}[sys.argv[1]]())
