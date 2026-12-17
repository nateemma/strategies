"""PreToolUse Edit|Write|MultiEdit: refuse to edit a shell script that is running right now (zsh reads scripts
incrementally, so an edit changes a running chain mid-way). Write a new script instead."""

import json
import subprocess
import sys
from pathlib import Path


d = json.load(sys.stdin)
path = (d.get("tool_input") or {}).get("file_path") or ""
p = Path(path)
if p.suffix not in (".sh", ".zsh") or not path:
    raise SystemExit(0)
target = str(p.resolve())
ps = subprocess.run(
    ["ps", "-axo", "pid=,command="], capture_output=True, check=False, text=True
).stdout
for line in ps.splitlines():
    pid, _, cmd = line.strip().partition(" ")
    toks = cmd.split()
    if not toks or not any(x in toks[0] for x in ("zsh", "bash", "sh")):
        continue
    if any(t.endswith(p.name) and target.endswith(t.lstrip("./")) for t in toks[1:]):
        print(
            f"{path} is running now (pid {pid}: {cmd[:120]}). Never edit a running chain script: zsh reads it "
            "incrementally. Write a new script (e.g. research/queue/<job>_after_queue.sh) instead.",
            file=sys.stderr,
        )
        raise SystemExit(2)
