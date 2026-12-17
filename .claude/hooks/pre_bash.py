"""PreToolUse Bash (docs/AGENT_CHECKS.md):
  1. refuse `git commit` / `git push` in the outer freqtrade checkout (upstream code; only user_data/strategies is ours)
  2. refuse to launch a heavy research job (run_folds, run_arm, a run_*.sh / *_after_queue.sh chain, freqtrade
     backtesting / hyperopt, a research train / matrix / capture) while another one is running -- parallel trainers
     caused OOM and Metal faults. A CPU-only job that is safe beside the queue: prefix AGENT_ALLOW_PARALLEL=1.
Exit 2 blocks the command and shows the reason to Claude."""

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path


STRAT = Path(__file__).resolve().parents[2]
OUTER = STRAT.parents[1]
GIT_WRITE = re.compile(r"\bgit\b(?:\s+-C\s+(\S+))?(?:\s+-\S+)*\s+(commit|push)\b")
LAUNCH = re.compile(
    r"(?:^|[;&|(]|\bnohup|\bzsh|\bbash|\bsh|python\S*)\s*(?:-\S+\s+)*(?:\S*/)?"
    r"(?:run_folds\.py|run_arm\.py|run_\w+\.sh|\w+_after_queue\.sh)\b"
    r"|\bfreqtrade\s+(?:backtesting|hyperopt)\b|-m\s+research\.\w+\.\w+\s+(?:train|matrix|capture)\b"
)
RUNNING = re.compile(
    r"run_folds[.]py|run_arm[.]py|(?:^|[/\s])run_\w+[.]sh|_after_queue[.]sh"
    r"|freqtrade (?:backtesting|hyperopt)|research[.]\w+[.]\w+ (?:train|matrix|capture)"
)


def block(msg: str) -> None:
    print(msg, file=sys.stderr)
    raise SystemExit(2)


def strip_heredocs(c: str) -> str:
    """drop heredoc bodies (file contents being written are data, not commands)"""
    out, end = [], None
    for ln in c.split("\n"):
        if end is not None:
            if ln.strip() == end:
                end = None
            continue
        out.append(ln)
        m = re.search(r"<<-?\s*(['\"]?)(\w+)\1", ln)
        if m:
            end = m.group(2)
    return "\n".join(out)


d = json.load(sys.stdin)
cmd = strip_heredocs((d.get("tool_input") or {}).get("command") or "")
cwd = d.get("cwd") or "."

for seg in re.split(r"&&|\|\||;|\n", cmd):
    m = re.match(r"\s*cd\s+(\S+)", seg)
    if m:
        try:
            nxt = Path(cwd, shlex.split(m.group(1))[0]).expanduser()
            cwd = str(nxt) if nxt.is_dir() else cwd
        except ValueError:
            pass
        continue
    g = GIT_WRITE.search(seg)
    if g:
        where = str(Path(cwd, g.group(1)).expanduser()) if g.group(1) else cwd
        top = subprocess.run(
            ["git", "-C", where, "rev-parse", "--show-toplevel"],
            capture_output=True,
            check=False,
            text=True,
        ).stdout.strip()
        if top and Path(top).resolve() == OUTER.resolve():
            block(
                f"`git {g.group(2)}` would run in the outer freqtrade checkout ({top}), which is upstream code. "
                "Commit only in user_data/strategies (cd there first)."
            )

if LAUNCH.search(cmd) and "AGENT_ALLOW_PARALLEL=1" not in cmd:
    ps = subprocess.run(
        ["ps", "-axo", "pid=,command="], capture_output=True, check=False, text=True
    ).stdout
    busy = [
        ln.strip()[:140] for ln in ps.splitlines() if RUNNING.search(ln) and "pre_bash.py" not in ln
    ]
    if busy:
        block(
            "another heavy research job is running -- one trainer / heavy job at a time:\n  "
            + "\n  ".join(busy[:5])
            + "\nWait for it (or queue behind it with the after-queue skill). If this job is CPU-only with existing "
            "models and safe beside it, prefix the command with AGENT_ALLOW_PARALLEL=1."
        )
