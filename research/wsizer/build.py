"""061: the score-sizer arm classes and fold plans (preregistration.json). Runs nothing.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.wsizer.build

Reads 060's score tables and thresholds (research/wfilter/results, unchanged; tables.json sha256 checked).
Writes NNNC/NNNC_RS_*.py (+ .json copied from NNNC_W_FREE's) and evaluation/folds/plan_<run id>.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
WF = STRAT / "research" / "wfilter" / "results"
HEAD = "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
DOC = "(feature 061, research/wsizer/build.py; GENERATED, preregistration.json)"
BASE = "NNNC_W_FREE"
SRC_PLAN = "plan_w_free_b150w.json"
ALL = tuple(f"f{i:02d}" for i in range(15))
TABLE = {"xa": "raw8_xa", "har": "har", "harxa": "har_xa", "cbgap": "cbgap"}   # harxa / cbgap: preregistration_<tag>.json
SEEDS = {k: 610 + k for k in range(1, 11)}
MIXIN = {"rs_combo": ("_combo_sizer", "ComboSizerMixin")}   # 068 (preregistration_combo.json); default 061's


def _thr(s: str) -> str:
    d = json.loads((WF / f"thresholds_{s}.json").read_text())
    return "{\n" + "".join(f"        {k!r}: {v!r},\n" for k, v in d.items()) + "    }"


def _table_body(s: str, weights=None) -> str:
    w = f"    SCORE_WEIGHTS = {weights!r}\n" if weights else ""
    return (f'    SCORE_SOURCE = "table"\n    SCORE_TABLE = "research/wfilter/results/scores_{s}.feather"\n'
            f"    SCORE_THRESHOLDS = {_thr(s)}\n{w}")


#: run id -> (class, folds, doc, class body builder)
def runs() -> dict:
    out = {"rs_neutral": ("NNNC_RS_NEUTRAL", ("f00", "f08"),
                          "instrument arm: raw8_xa tags, weights (1, 1); must equal w_free",
                          lambda: _table_body("raw8_xa", (1.0, 1.0)))}
    for tag, s in TABLE.items():
        out[f"rs_{tag}"] = (f"NNNC_RS_{tag.upper()}", ALL, ("065 Coinbase-gap score sizer, preregistration_cbgap.json" if s == "cbgap" else f"range_hit_h8 score sizer on {s} scores"),
                            lambda s=s: _table_body(s))
    out["rs_combo"] = ("NNNC_RS_COMBO", ALL, "068 combined sizer: raw8_xa range-hit flag x Coinbase-gap flag, "
                       "preregistration_combo.json",
                       lambda: _table_body("raw8_xa") + '    SCORE2_TABLE = "research/wfilter/results/scores_cbgap.feather"\n'
                       f"    SCORE2_THRESHOLDS = {_thr('cbgap')}\n")
    for k, seed in SEEDS.items():
        out[f"rsp{k:02d}"] = (f"NNNC_RS_PL{k:02d}", ALL, f"placebo sizer: seeded (pair, day) hash below 0.5, seed {seed}",
                              lambda seed=seed: f'    SCORE_SOURCE = "placebo"\n    SCORE_PLACEBO_SEED = {seed}\n')
    return out


def check_tables() -> None:
    """060's tables must match its tables.json; a later table (har_xa) is recorded in tables_added.json on first
    build and must match it afterwards"""
    want = json.loads((WF / "tables.json").read_text())
    added_p = HERE / "tables_added.json"
    added = json.loads(added_p.read_text()) if added_p.exists() else {}
    for s in TABLE.values():
        name = f"scores_{s}.feather"
        h = hashlib.sha256((WF / name).read_bytes()).hexdigest()
        ref = want.get(name, added.get(name))
        if ref is None:
            added[name] = h
        elif h != ref:
            raise SystemExit(f"REFUSED: {name} differs from its recorded sha256")
    added_p.write_text(json.dumps(added, indent=1) + "\n")


def main() -> int:
    check_tables()
    bj = json.loads((STRAT / "NNNC" / f"{BASE}.json").read_text())
    sp = json.loads((STRAT / "evaluation" / "folds" / SRC_PLAN).read_text())
    for rid, (cls, folds, doc, body) in runs().items():
        mod, mix = MIXIN.get(rid, ("_score_sizer", "ScoreSizerMixin"))
        (STRAT / "NNNC" / f"{cls}.py").write_text(
            f'{HEAD}"""{doc} {DOC}."""\n\nimport sys\nfrom pathlib import Path\n\n'
            "sys.path.append(str(Path(__file__).parent))\n\n"
            f"from {mod} import {mix}  # noqa: E402\nfrom {BASE} import {BASE}  # noqa: E402\n\n\n"
            f"class {cls}({mix}, {BASE}):\n{body()}")
        (STRAT / "NNNC" / f"{cls}.json").write_text(json.dumps(dict(bj, strategy_name=cls), indent=4) + "\n")
        p = {k: v for k, v in sp.items() if k not in ("folds", "note", "derived_from")}
        p.update(run_id=rid, base_strategy=cls, derived_from=SRC_PLAN,
                 note=f"061 range-hit score sizer arm {rid} (research/wsizer/preregistration.json)")
        p["folds"] = [dict(f, strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{rid}_{f['fold_id']}",
                           status="planned") for f in sp["folds"] if f["fold_id"] in folds]
        if "thresholds" in sp:
            p["thresholds"] = {k: v for k, v in sp["thresholds"].items() if k in folds}
        if len(p["folds"]) != len(folds):
            raise SystemExit(f"REFUSED: {rid}: {len(p['folds'])} folds, expected {len(folds)}")
        (STRAT / "evaluation" / "folds" / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
        print(f"   {rid}: {cls}, {len(p['folds'])} folds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
