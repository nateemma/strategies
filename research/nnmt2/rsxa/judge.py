"""mt2drsxa (research/nnmt2/rsxa/preregistration.json): primary = the 057 card's signal-head verdict; secondary =
judge_one(mt2drsxa, mt2d); descriptive = judge_one vs mt2drs / mt2dxa and the three cards' return-skill tables.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.rsxa.judge
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from research.nnnc_switches.judge import judge_one

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "model_check" / "runs"
CARDS = {"mt2drsxa": "nnmt2__NNMT2_LR_RI_TBA_BT_DIR_RSXA__058_mt2drsxa",
         "mt2drs": "nnmt2__NNMT2_LR_RI_TBA_BT_DIR_RS__057_mt2drs",
         "mt2dxa": "nnmt2__NNMT2_LR_RI_TBA_BT_DIR_XA__057_mt2dxa",
         "mt2d": "nnmt2__NNMT2_LR_RI_TBA_BT_DIR__041_mt2d"}


def _card(run: str) -> dict:
    t = (RUNS / run / "card.md").read_text()
    v = re.search(r"## Verdict \(signal\): \*\*(\w+)\*\*", t)
    skill = t.split("### Skill vs realised forward return", 1)[1].split("\n### ", 1)[0].strip() if \
        "### Skill vs realised forward return" in t else ""
    return {"verdict": v.group(1) if v else None, "skill_table": skill}


def main() -> int:
    pr = json.loads((HERE / "preregistration.json").read_text())
    cards = {k: _card(r) for k, r in CARDS.items() if (RUNS / r / "card.md").is_file()}
    out = {"preregistration": "research/nnmt2/rsxa/preregistration.json",
           "primary": {"card": f"research/model_check/runs/{CARDS['mt2drsxa']}/card.md",
                       "verdict_signal": cards.get("mt2drsxa", {}).get("verdict")},
           "secondary": judge_one(pr, "mt2drsxa", "mt2d"),
           "descriptive": {"vs_mt2drs": judge_one(pr, "mt2drsxa", "mt2drs"),
                           "vs_mt2dxa": judge_one(pr, "mt2drsxa", "mt2dxa"),
                           "cards": cards}}
    (HERE / "verdict.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    s = out["secondary"]
    print(f"primary (card, signal head): {out['primary']['verdict_signal']}")
    print(f"secondary vs mt2d: {s.get('verdict')} {s.get('failed')} arm {s.get('arm_pp')} vs {s.get('ctl_pp')} pp; "
          f"early {s.get('early_gain_pp')}, late {s.get('late_gain_pp')}; paired {s.get('paired')}")
    for k, c in cards.items():
        print(f"\n## {k}: {c['verdict']}\n{c['skill_table']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
