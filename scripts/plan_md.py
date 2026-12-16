"""Generate docs/PLAN.md (rendered by GitHub) from the data block of docs/plan-page.html, the single source.

    python3 scripts/plan_md.py      # from user_data/strategies
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "plan-page.html"
OUT = ROOT / "docs" / "PLAN.md"
PAGE_URL = "https://claude.ai/artifact/9YrA5xvamRP6o2gkH3dY7V"   # the published page (opens for others once the owner shares it)


def main(argv) -> int:
    html = PAGE.read_text()
    m = re.search(r'<script id="plan-data" type="application/json">(.*?)</script>', html, re.S)
    d = json.loads(m.group(1))
    st = {"done": "done", "current": "**current**", "next": "not started"}
    pill = {"met": "met", "progress": "**in progress**", "open": "open"}
    cell = lambda s: str(s).replace("|", "\\|")
    L = ["# Strategies Research Plan", "",
         f"_Updated {d['asOf']}. Generated from [plan-page.html](plan-page.html) by `scripts/plan_md.py`; "
         "do not edit by hand._" + (f" [Full page]({PAGE_URL})." if PAGE_URL else ""), "",
         d["lede"], "", f"> [!NOTE]\n> {d['draft']}", "",
         "## Main line: a book worth running", "", "| | Step | State | Notes |", "|---|---|---|---|"]
    for p in d["phases"]:
        L.append(f"| {p['id']} | {cell(p['name'])} | {st[p['state']]} | {cell(p.get('note', ''))} |")
        for g in p.get("gatesAfter") or []:
            L.append(f"| ◆ {g['id']} | **Gate:** {cell(g['label'])} | | |")
    L += ["", "## Goals for a book (since 16 Dec 2026)", "", "| Goal | State | Notes |", "|---|---|---|"]
    L += [f"| {cell(g['name'])} | {pill[g['state']]} | {cell(g['note'])} |" for g in d["goals"]]
    for title, key in (("Needs the owner", "needsYou"), ("Claude does next", "claude")):
        L += ["", f"## {title}"]
        for gr in d[key]:
            L += ["", f"**{gr['title']}**", ""]
            L += [f"- {it['text']}" + (f" _({it['rel']})_" if it.get("rel") else "") for it in gr["items"]]
    L += ["", "## Candidates waiting on fresh data", "", "| Candidate | Venue | Last verdict | Next check |", "|---|---|---|---|"]
    L += [f"| {cell(c['name'])} | {c['venue']} | {cell(c['verdict'])} | {cell(c['next'])} |" for c in d["candidates"]]
    L += ["", "## Tracks", "", "| Track | State | Notes |", "|---|---|---|"]
    L += [f"| {cell(t['name'])} | {pill[t['state']]} | {cell(t['note'])} |" for t in d["tracks"]]
    L += ["", "## How we got here", ""]
    L += [f"- **{e['when']} · {e['name']}:** {e['text']}" for e in d["eras"]]
    L += ["", "## Recent results", ""]
    L += [f"- **{r['date']}:** {r['text']}" for r in d["recent"]]
    L += ["", "---", "", d["footer"] + " Full record: [RESEARCH_LOG.md](RESEARCH_LOG.md).", ""]
    OUT.write_text("\n".join(L))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
