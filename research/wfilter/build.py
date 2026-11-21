"""060: the score-filter arm classes and fold plans (preregistration.json). Runs nothing.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.wfilter.build

Needs results/thresholds_<set>.json and results/scores_<set>.feather (research.wfilter.scores). Writes
NNNC/NNNC_WF_*.py (+ .json copied from NNNC_W_FREE's), evaluation/folds/plan_<run id>.json and
results/tables.json (sha256 of each score table the classes read).
"""
from __future__ import annotations

import hashlib
import json
import sys

from research.wfilter.scores import HERE, OUT, STRAT

HEAD = "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
DOC = "(feature 060, research/wfilter/build.py; GENERATED, preregistration.json)"
BASE = "NNNC_W_FREE"
SRC_PLAN = "plan_w_free_b150w.json"
ALL = tuple(f"f{i:02d}" for i in range(15))
TABLE = {"xa": "raw8_xa", "har": "har"}

#: run id -> (class, folds, doc, extra class body builder)
def runs() -> dict:
    out = {"wf_neutral": ("NNNC_WF_NEUTRAL", ("f00", "f08"), "instrument arm: source 'none', must equal w_free",
                          lambda: '    SCORE_SOURCE = "none"\n')}
    for tag, s in TABLE.items():
        out[f"wf_{tag}"] = (f"NNNC_WF_{tag.upper()}", ALL, f"range_hit_h8 score filter on {s} scores",
                            lambda s=s: (f'    SCORE_SOURCE = "table"\n'
                                         f'    SCORE_TABLE = "research/wfilter/results/scores_{s}.feather"\n'
                                         f"    SCORE_THRESHOLDS = {_thr(s)}\n"))
    for k in range(1, 11):
        out[f"wfp{k:02d}"] = (f"NNNC_WF_PL{k:02d}", ALL, f"placebo filter: seeded hash below 0.5, seed {600 + k}",
                              lambda k=k: f'    SCORE_SOURCE = "placebo"\n    SCORE_PLACEBO_SEED = {600 + k}\n')
    return out


def _thr(s: str) -> str:
    d = json.loads((OUT / f"thresholds_{s}.json").read_text())
    return "{\n" + "".join(f"        {k!r}: {v!r},\n" for k, v in d.items()) + "    }"


def main() -> int:
    tables = {}
    for s in TABLE.values():
        p = OUT / f"scores_{s}.feather"
        tables[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "tables.json").write_text(json.dumps(tables, indent=1) + "\n")
    bj = json.loads((STRAT / "NNNC" / f"{BASE}.json").read_text())
    sp = json.loads((STRAT / "evaluation" / "folds" / SRC_PLAN).read_text())
    for rid, (cls, folds, doc, body) in runs().items():
        (STRAT / "NNNC" / f"{cls}.py").write_text(
            f'{HEAD}"""{doc} {DOC}."""\n\nimport sys\nfrom pathlib import Path\n\n'
            "sys.path.append(str(Path(__file__).parent))\n\n"
            f"from _score_filter import ScoreFilterMixin  # noqa: E402\nfrom {BASE} import {BASE}  # noqa: E402\n\n\n"
            f"class {cls}(ScoreFilterMixin, {BASE}):\n{body()}")
        (STRAT / "NNNC" / f"{cls}.json").write_text(json.dumps(dict(bj, strategy_name=cls), indent=4) + "\n")
        p = {k: v for k, v in sp.items() if k not in ("folds", "note", "derived_from")}
        p.update(run_id=rid, base_strategy=cls, derived_from=SRC_PLAN,
                 note=f"060 range-hit width filter arm {rid} (research/wfilter/preregistration.json)")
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
