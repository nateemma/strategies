"""Stop (docs/AGENT_CHECKS.md): if this session edited Python in user_data/strategies, re-run the agent checks on the
edited files and the fast test suite (AGENT_GUIDE "Tests": Framework/tests utils/tests SimpleTrigger/tests evaluation, plus
research/<study>/tests of edited studies). Failures not in .claude/hooks/test_baseline.txt block finishing (exit 2,
reason to Claude). At most 2 blocks in a row, then it lets the turn end with a warning. Budget 75 s: over it, it warns
and does not block."""

import json
import re
import subprocess
import sys
from pathlib import Path


H = Path(__file__).resolve().parent
STRAT = H.parents[1]
PY = STRAT.parents[1] / ".venv" / "bin" / "python"
sys.path.insert(0, str(STRAT / "scripts" / "checks"))
import agent_checks as ac  # noqa: E402


FAST = ["Framework/tests", "utils/tests", "SimpleTrigger/tests", "evaluation"]
BUDGET = 75


def warn(msg: str) -> None:
    print(json.dumps({"systemMessage": msg}))
    raise SystemExit(0)


d = json.load(sys.stdin)
sid = d.get("session_id", "none")
state, count = H / ".state" / f"{sid}.txt", H / ".state" / f"{sid}.blocks"
if not state.is_file():
    raise SystemExit(0)
rels = sorted({r for r in state.read_text().split() if (STRAT / r).is_file()})
blocks = int(count.read_text()) if count.is_file() else 0
if not d.get("stop_hook_active"):
    blocks = 0
if not any(r.endswith(".py") for r in rels):
    state.unlink()
    raise SystemExit(0)
if blocks >= 2:
    count.unlink(missing_ok=True)
    warn(
        "agent checks: still failing after 2 attempts -- finishing anyway; see the last report above."
    )

problems = ac.check_files([str(STRAT / r) for r in rels])
dirs = list(FAST)
for r in rels:
    m = re.match(r"research/([^/]+)/", r)
    if m and (STRAT / "research" / m.group(1) / "tests").is_dir():
        dirs.append(f"research/{m.group(1)}/tests")
try:
    t = subprocess.run(
        [
            str(PY),
            "-m",
            "pytest",
            *sorted(set(dirs)),
            "-q",
            "-p",
            "no:cacheprovider",
            "-rfE",
            "--no-header",
        ],
        cwd=STRAT,
        capture_output=True,
        check=False,
        text=True,
        timeout=BUDGET,
    )
except subprocess.TimeoutExpired:
    warn(
        f"agent checks: fast tests exceeded {BUDGET}s and were not judged -- run them yourself before relying on them."
    )
base = {
    ln.strip()
    for ln in (H / "test_baseline.txt").read_text().splitlines()
    if ln.strip() and not ln.startswith("#")
}
failed = re.findall(r"^(?:FAILED|ERROR) (\S+)", t.stdout, re.MULTILINE)
new = [f for f in failed if f not in base]
if t.returncode not in (0, 1) and not failed:
    new.append(
        f"pytest exit {t.returncode}: " + (t.stdout + t.stderr).strip().splitlines()[-1][:200]
    )
if problems or new:
    count.write_text(str(blocks + 1))
    print(
        "Not done yet -- the Stop hook found new problems (docs/AGENT_CHECKS.md):", file=sys.stderr
    )
    for p in problems:
        print("  check: " + p, file=sys.stderr)
    for f in new:
        print("  test:  " + f, file=sys.stderr)
    if new:
        print(
            "Rerun to see why: ../../.venv/bin/python -m pytest -q -p no:cacheprovider "
            + " ".join(new[:5]),
            file=sys.stderr,
        )
    raise SystemExit(2)
state.unlink()
count.unlink(missing_ok=True)
