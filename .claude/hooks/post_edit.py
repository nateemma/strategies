"""PostToolUse Edit|Write|MultiEdit: run scripts/checks/agent_checks.py on the changed file (new findings vs HEAD only)
and record the file for the Stop hook. Exit 2 shows the findings to Claude (the edit itself already happened)."""

import json
import sys
from pathlib import Path


H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parents[1] / "scripts" / "checks"))
import agent_checks as ac  # noqa: E402


d = json.load(sys.stdin)
path = (d.get("tool_input") or {}).get("file_path") or ""
rel = ac._rel(path) if path else None
if rel is None:
    raise SystemExit(0)
state = H / ".state"
state.mkdir(exist_ok=True)
with (state / f"{d.get('session_id', 'none')}.txt").open("a") as f:
    f.write(rel + "\n")
res = ac.check_files([path])
if res:
    print(
        "agent checks -- new findings in this edit (fix them, or mark a deliberate exception on the line with "
        "`# noqa: <code>`; docs/AGENT_CHECKS.md):\n" + "\n".join(res),
        file=sys.stderr,
    )
    raise SystemExit(2)
