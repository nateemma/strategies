"""Checks for mistakes agents have made more than once in this repo (see docs/AGENT_CHECKS.md).

Every check judges only what a change ADDS: a file's findings are compared with the same file at HEAD (or with the
staged index's parent), so the repo's existing baseline never blocks an edit. A deliberate exception is marked on the
line with `# noqa: AGTxxx` (or `# agent-ok: AGTxxx` in shell / JSON-free text).

  AGT001  a class attribute *_params is a dict literal without a **Parent.<attr> spread (inherited keys are dropped;
          3d3994b6 ran with stop-loss grace off)
  AGT002  Framework/ imports a strategy family package (Framework stays strategy-agnostic)
  AGT003  a test mutates sys.path (821f4d11 broke a sibling suite)
  AGT004  a home-directory path (/Users/<name>, /home/<name>) in committed text (public repo; scrubs 1924cbf1, c2084992)
  AGT005  a config sets "datadir" (freqtrade ignores it; only --datadir works; eae9228a)
  AGT006  a chain script runs freqtrade / run_folds without loading ~/.freqtrade_env, or has a self-matching pgrep -f
  RUF:*   new ruff findings in F821 F811 F823 E9 B006 (undefined / redefined names, syntax, mutable defaults)

    python scripts/checks/agent_checks.py file <path>...   # each file vs HEAD
    python scripts/checks/agent_checks.py staged           # the index vs HEAD (git pre-commit)
    python scripts/checks/agent_checks.py range <a>..<b>   # AGT004 on lines added in a commit range (git pre-push)
Exit 1 and one line per new finding on stderr when anything new is found.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


STRAT = Path(__file__).resolve().parents[2]
RUFF = STRAT.parents[1] / ".venv" / "bin" / "ruff"
RUFF_RULES = "F821,F811,F823,E9,B006"
FAMILIES = {
    "NNNC",
    "NNMT",
    "NNPredict",
    "NNWavelet",
    "SimpleTrigger",
    "Basket",
    "Reversion",
    "Funding",
    "SimpleStrategies",
    "TSPredict",
    "Sklearn",
    "Anomaly",
    "Discriminators",
}
HOME = re.compile(r"/(?:Users|home)/(?!runner\b|user\b|username\b|you\b|<)[A-Za-z][\w.-]*")
TEXT_EXT = {
    ".py",
    ".sh",
    ".md",
    ".json",
    ".jsonl",
    ".txt",
    ".log",
    ".csv",
    ".toml",
    ".yml",
    ".yaml",
    ".cfg",
    ".ini",
    ".html",
    ".zsh",
    "",
}
HEAVY = re.compile(r"\bfreqtrade\b(?!_env)|run_folds\.py|run_arm\.py|\bresearch\.\w+\.\w+\b")


def _git(*a: str) -> str:
    return subprocess.run(
        ["git", *a], cwd=STRAT, capture_output=True, check=False, text=True
    ).stdout


def _ok(line: str, code: str) -> bool:
    return bool(re.search(rf"(?:noqa|agent-ok):[^\n]*\b{code}\b", line))


# ---- individual checks: (code, message) per finding, line text kept for noqa --------------------------------------
def _params(tree: ast.AST, lines: list[str]) -> list[tuple[str, str]]:
    out = []
    for c in ast.walk(tree):
        if not isinstance(c, ast.ClassDef):
            continue
        bases = {getattr(b, "id", getattr(b, "attr", "")) for b in c.bases} - {
            "object",
            "ABC",
            "Generic",
            "IStrategy",
        }
        if not bases:
            continue
        for s in c.body:
            if (
                isinstance(s, (ast.Assign, ast.AnnAssign))
                and isinstance(s.value, ast.Dict)
                and None not in s.value.keys
            ):
                for t in s.targets if isinstance(s, ast.Assign) else [s.target]:
                    if (
                        isinstance(t, ast.Name)
                        and t.id.endswith("_params")
                        and not _ok(lines[s.lineno - 1], "AGT001")
                    ):
                        out.append(
                            (
                                "AGT001",
                                f"{c.name}.{t.id} is a dict literal without **Parent.{t.id}: inherited "
                                "keys are dropped. Merge: {**Parent." + t.id + ", ...}",
                            )
                        )
    return out


def _framework(tree: ast.AST, lines: list[str]) -> list[tuple[str, str]]:
    out = []
    for n in ast.walk(tree):
        mods = (
            [a.name for a in n.names]
            if isinstance(n, ast.Import)
            else [n.module or ""]
            if isinstance(n, ast.ImportFrom)
            else []
        )
        for m in mods:
            if m.split(".")[0] in FAMILIES and not _ok(lines[n.lineno - 1], "AGT002"):
                out.append(
                    (
                        "AGT002",
                        f"Framework/ imports the strategy family '{m}': register family specifics at "
                        "runtime from the strategy instead",
                    )
                )
    return out


def _syspath(tree: ast.AST, lines: list[str]) -> list[tuple[str, str]]:
    out = []
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in ("insert", "append")
            and ast.unparse(n.func.value) == "sys.path"
            and not _ok(lines[n.lineno - 1], "AGT003")
        ):
            out.append(
                (
                    "AGT003",
                    "a test mutates sys.path (leaks into sibling suites): use monkeypatch.syspath_prepend "
                    "or the conftest",
                )
            )
    return out


def _home(text: str) -> list[tuple[str, str]]:
    return [
        (
            "AGT004",
            f"home-directory path '{m.group(0)}' (the repo is public): use a repo-relative path or $HOME",
        )
        for ln in text.splitlines()
        if not _ok(ln, "AGT004")
        for m in HOME.finditer(ln)
    ]


def _datadir(text: str) -> list[tuple[str, str]]:
    try:
        d = json.loads(text)
    except ValueError:
        return []
    found = []

    def walk(x):
        if isinstance(x, dict):
            found.extend(k for k in x if k == "datadir")
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(d)
    return [
        (
            "AGT005",
            'config key "datadir" is ignored by freqtrade: pass --datadir on the command line',
        )
    ] * len(found)


def _chain(text: str) -> list[tuple[str, str]]:
    out = []
    code = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    body = "\n".join(code)
    if (
        HEAVY.search(body)
        and ".freqtrade_env" not in body
        and "zsh -ic" not in body
        and not _ok(text, "AGT006")
    ):
        out.append(
            (
                "AGT006",
                "the script runs freqtrade / research jobs without loading ~/.freqtrade_env "
                "(set -a; . $HOME/.freqtrade_env; set +a)",
            )
        )
    for ln in code:
        for m in re.finditer(r"pgrep\s+-f\w*\s+([\"'])(.*?)\1", ln):
            if "[" not in m.group(2) and not _ok(ln, "AGT006"):
                out.append(
                    (
                        "AGT006",
                        f'pgrep -f "{m.group(2)}" matches its own command line: bracket one '
                        "character, e.g. run_folds[.]py",
                    )
                )
    return out


def _ruff(text: str, rel: str) -> list[tuple[str, str]]:
    if not RUFF.exists():
        return []
    r = subprocess.run(
        [
            str(RUFF),
            "check",
            "--select",
            RUFF_RULES,
            "--output-format",
            "json",
            "--no-cache",
            "--stdin-filename",
            rel,
            "-",
        ],
        cwd=STRAT,
        input=text,
        capture_output=True,
        check=False,
        text=True,
    )
    try:
        return [(f"RUF:{x['code']}", x["message"]) for x in json.loads(r.stdout or "[]")]
    except ValueError:
        return []


def findings(rel: str, text: str) -> list[tuple[str, str]]:
    p = Path(rel)
    out = []
    if p.suffix in TEXT_EXT:
        out += _home(text)
    if p.suffix == ".py":
        lines = text.splitlines() or [""]
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        if tree is not None:
            out += _params(tree, lines)
            if rel.startswith("Framework/") and "/tests/" not in rel:
                out += _framework(tree, lines)
            if p.name.startswith("test_"):
                out += _syspath(tree, lines)
        out += _ruff(text, rel)
    elif p.suffix == ".json" and rel.startswith("config/"):
        out += _datadir(text)
    elif p.suffix in (".sh", ".zsh") and (
        rel.startswith("research/") or rel.startswith("scripts/")
    ):
        out += _chain(text)
    return out


def new_findings(rel: str, before: str, after: str) -> list[tuple[str, str]]:
    old = Counter(findings(rel, before))
    out = []
    for f in findings(rel, after):
        if old[f] > 0:
            old[f] -= 1
        else:
            out.append(f)
    return out


def _rel(path: str) -> str | None:
    try:
        return str(Path(path).resolve().relative_to(STRAT))
    except ValueError:
        return None


def _head(rel: str, ref: str = "HEAD") -> str:
    r = subprocess.run(
        ["git", "show", f"{ref}:{rel}"], cwd=STRAT, capture_output=True, check=False, text=True
    )
    return r.stdout if r.returncode == 0 else ""


def check_files(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        rel = _rel(p)
        if rel is None or not (STRAT / rel).is_file() or (STRAT / rel).stat().st_size > 5_000_000:
            continue
        try:
            text = (STRAT / rel).read_text()
        except UnicodeDecodeError:
            continue
        out += [f"{rel}: {c} {m}" for c, m in new_findings(rel, _head(rel), text)]
    return out


def check_staged() -> list[str]:
    out = []
    for rel in _git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines():
        r = subprocess.run(["git", "show", f":{rel}"], cwd=STRAT, capture_output=True, check=False)
        if r.returncode or len(r.stdout) > 5_000_000:
            continue
        try:
            text = r.stdout.decode()
        except UnicodeDecodeError:
            continue
        out += [f"{rel}: {c} {m}" for c, m in new_findings(rel, _head(rel), text)]
    return out


def check_range(rng: str) -> list[str]:
    out, cur = [], None
    for ln in _git("diff", "--unified=0", "--no-color", rng).splitlines():
        if ln.startswith("+++ "):
            cur = ln[6:] if ln.startswith("+++ b/") else None
        elif ln.startswith("+") and cur and Path(cur).suffix in TEXT_EXT:
            out += [f"{cur}: {c} {m}" for c, m in _home(ln[1:])]
    return out


def main(argv: list[str]) -> int:
    mode, rest = argv[0], argv[1:]
    res = (
        check_files(rest)
        if mode == "file"
        else check_staged()
        if mode == "staged"
        else check_range(rest[0])
    )
    for r in res:
        print(r, file=sys.stderr)
    return 1 if res else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
