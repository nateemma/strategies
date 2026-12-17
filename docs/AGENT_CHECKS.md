# Agent checks

Mistakes agents made here more than once are enforced mechanically, not by adding lines to the guide.
Guidance (AGENT_GUIDE.md, the constitution) says *why*; these make it hold. Every check judges only what a
change **adds** -- the repo's existing baseline (about 35k ruff findings, old logs with home paths) never blocks an edit.

## What runs, and when

| When | What | Where |
|---|---|---|
| After every Edit/Write (Claude Code) | `scripts/checks/agent_checks.py file <path>`: new findings vs HEAD block with the reason shown to Claude | `.claude/hooks/post_edit.py` |
| Before an Edit/Write of a `.sh` | refuse if that script is running now (zsh reads scripts incrementally) | `.claude/hooks/pre_edit.py` |
| Before a Bash command | refuse `git commit`/`push` in the outer freqtrade checkout; refuse launching a heavy research job while one runs (`AGENT_ALLOW_PARALLEL=1` for a CPU-only job that is safe beside it) | `.claude/hooks/pre_bash.py` |
| When Claude finishes a turn that edited Python | agent checks on the edited files + the fast tests (AGENT_GUIDE "Tests"); new failures block finishing, at most twice in a row; 75 s budget | `.claude/hooks/stop_checks.py`, baseline `.claude/hooks/test_baseline.txt` |
| Any `git commit` (also runner chains) | agent checks on the staged content vs HEAD | `scripts/checks/git-pre-commit` |
| Any `git push` | no added line in the outgoing commits contains a home-directory path | `scripts/checks/git-pre-push` |
| Always | deny: `git add -A/--all/./-u`, `git commit -a`, `git push -f/--force`, `pkill`, `killall`, `setup.sh -i` | `.claude/settings.json` |

## Checks (`scripts/checks/agent_checks.py`)

| Code | Catches | Evidence |
|---|---|---|
| AGT001 | a class attribute `*_params` written as a dict literal without `**Parent.<attr>` (drops inherited keys) | 3d3994b6 (stop-loss grace ran disabled) |
| AGT002 | `Framework/` importing a strategy family package | 7d92174f; memory "framework stays strategy-agnostic" |
| AGT003 | a test mutating `sys.path` | 821f4d11 (broke a sibling suite) |
| AGT004 | a home-directory path (`/Users/<name>`, `/home/<name>`) -- the repo is public | 1924cbf1, c2084992, da518f45 (scrubs) |
| AGT005 | a config setting `"datadir"` (freqtrade ignores it; pass `--datadir`) | eae9228a |
| AGT006 | a chain script running freqtrade / research jobs without `~/.freqtrade_env`, or a self-matching `pgrep -f` | 48ed0ebb; chains that died on a missing secret |
| RUF:* | new ruff F821 (undefined name -- invented APIs), F811, F823, E9 (syntax), B006 | |

A deliberate exception: put `# noqa: AGTxxx` (or `agent-ok: AGTxxx` in shell) on the line, with the reason.
For a reviewed commit that must bypass the git hooks: `git commit --no-verify`.

## Setup

- Claude Code reads hooks from the project it starts in. Sessions usually start in the outer freqtrade checkout, whose
  `.claude/settings.json` (untracked; upstream repo) carries the same hooks and deny rules as this repo's
  `.claude/settings.json`, pointing at `user_data/strategies/.claude/hooks/run`. Keep the two in step.
- Git hooks: `zsh scripts/checks/install_git_hooks.sh` (re-run after a fresh clone).
- Hook state (per-session list of edited files) lives in `.claude/hooks/.state/` (gitignored).

## Running by hand

```
../../.venv/bin/python scripts/checks/agent_checks.py file <path>...   # vs HEAD
../../.venv/bin/python scripts/checks/agent_checks.py staged
../../.venv/bin/python scripts/checks/agent_checks.py range <a>..<b>   # home paths in added lines
```

## Not mechanised (guidance only)

Stale artifacts reused as fresh, time/index misalignment, smoke tests that leak a blinded result: these stay with the
constitution (Principles IV, V) and the `prereg-arm` skill's instrument check.
