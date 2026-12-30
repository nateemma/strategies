# Claude Code skills for this research repo

Four [Claude Code skills](https://docs.claude.com/en/docs/claude-code/skills) that encode the repo's research
workflow, so every study is run the same way. Each skill is a folder with a `SKILL.md` (instructions Claude
follows); there is no code in them — they point at the scripts and examples already in this repo.

| Skill | Use it for | Invoke |
|---|---|---|
| `prereg-arm` | Pre-register and run a backtest arm (veto, sizer, filter, stack) against comparators and 10 random placebos, with an instrument check before any P&L is read and a tiered verdict | `/prereg-arm <what the arm changes, comparator, study folder>` |
| `after-queue` | Start a job automatically after the running GPU/research queue finishes, then commit its outputs | `/after-queue <command, outputs, what to wait for>` |
| `record-result` | Add a finished verdict to the shared research log (`docs/RESEARCH_LOG.md`) and to project memory, check the README and agent guide still agree with it, and check the outputs are committed | `/record-result` |
| `backlog` | Work the backlog (`docs/BACKLOG.md`) unattended: record what finished, re-check blockers, take the next unblocked item, park questions for the owner | `/backlog`, or `/loop /backlog` |

Claude also picks a skill up on its own when a request matches its description (e.g. "pre-register and run…",
"run it after the current studies").

## Setup

Claude Code loads project skills from `.claude/skills/` in the directory it is started in.

- **Started in `user_data/strategies`:** nothing to do.
- **Started in the freqtrade root** (the usual case — the outer repo is upstream freqtrade, so its `.claude/` is
  not versioned): link the skills in once:
  ```sh
  cd <freqtrade root>
  mkdir -p .claude/skills
  for s in prereg-arm after-queue record-result backlog; do
    ln -sfn ../../user_data/strategies/.claude/skills/$s .claude/skills/$s
  done
  ```
  Restart Claude Code (or start a new session); the skills appear in `/` completion.

Edit the copies here, in `user_data/strategies/.claude/skills/`, and commit them; the links pick up changes.

## What the skills assume

- freqtrade installed with its venv at `<freqtrade root>/.venv`; this repo at `<freqtrade root>/user_data/strategies`.
- Exchange/API settings in `~/.freqtrade_env` (sourced by the runners; never put secrets in the repo).
- The walk-forward harness in `evaluation/` (`run_folds.py`, fold plans in `evaluation/folds/`) and the model-key
  check in `research/model_check/adapters/nnnc.py`.
- Worked examples the skills copy from: `research/calib_sizer/` (`preregistration_stack.json`, `stack.py`,
  `run_stack.sh`, `preregistration_veto_arm.json`, `veto_arm.py`), `NNNC/NNNC_CS_VETO_KRK.py`, and
  `research/queue/run_stack_nets_after_queue.sh`.
- Apple Silicon / MLX: one trainer or heavy GPU job at a time; CPU-only backtests (`FT_MLX_DEVICE=cpu`) may run
  beside it.

## Rules the skills enforce

- Pre-register (and commit) before any result exists; follow-ups are dated amendments; disclose anything already seen.
- Placebos remove at the same level as the arm (per run vs per bar) and are share-matched; if the instrument
  check fails, no P&L is read.
- Report both halves (early/late folds), never only the total; verdicts are tiers (KEPT_STRONG / KEPT / DROPPED) —
  a return target is a goal, not a filter.
- Stage files explicitly (never `git add -A`); commit only in this repo; never edit a running shell chain in place;
  never touch running trade/dry-run bots or recorders; data downloads need the owner's permission.

`record-result` writes to *your* Claude Code project memory (`~/.claude/projects/<slug>/memory/`), which is
personal and not part of this repo.
