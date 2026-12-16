# Implementation Plan: Cash-Hurdle Return Goals

**Branch**: `077-cash-hurdle-goals` (spec folder; commits to master) | **Date**: 2026-12-16 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/077-cash-hurdle-goals/spec.md`

## Summary

Replace the 10 %/yr pass/fail goal with a cash floor: a book must beat the US 3-month T-bill rate of the same days by
>= 3 points per year in each half (and on blind folds). One small module, `research/cash_hurdle/cash.py`, loads a
committed daily rate table (FRED DTB3, fetched with the owner's permission 2026-12-16), computes the cash %/yr of any
set of days on the books' own basis (simple average annual rate), adds floor fields to a book's per-half figures, and
writes a restatement of the current candidates from committed results. The maker-study verdicts (`mk`, `m1`) gain the
floor fields; the record-result skill reports them for every new verdict; the goals are rewritten in the research-log
reading guide, the public plan page / PLAN.md and the working notes.

## Technical Context

**Language/Version**: Python 3.12 (the freqtrade virtualenv `.venv`)

**Primary Dependencies**: pandas, numpy (already present); no new packages

**Storage**: committed files: `research/cash_hurdle/dtb3_raw.csv` (as fetched) and `research/cash_hurdle/dtb3.json`
(manifest: source URL, series, fetch date, first/last date, sha256); outputs `research/cash_hurdle/out/*.json`

**Testing**: pytest unit tests in `research/cash_hurdle/tests/` (period cash on hand-checkable ranges, floor
arithmetic, refusal beyond coverage, holiday carry-forward)

**Target Platform**: macOS (Apple Silicon), CPU only, offline after the one fetch

**Project Type**: research tooling inside the strategies repository (library module + CLI subcommands)

**Performance Goals**: n/a (a few thousand rows)

**Constraints**: no change to running bots or recorders; earlier verdict contents unchanged (fields added in new files
or alongside); public repository, plain words, no personal details

**Scale/Scope**: 1 module (~150 lines), 2 verdict hooks, 1 skill step, 4 documents

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle / constraint | Check |
|---|---|
| I. Evaluate in the deployment regime | PASS: the floor is judged per half on the current regime (2023-26) and on blind folds; 2022 keeps its own risk goal |
| II. Persistence across distant eras (non-negotiable) | PASS: the floor must hold in BOTH halves separately and on blind folds; the 2022 risk goal stays |
| III. Learnability is not edge | n/a (no models) |
| IV. Verify parameters are live | PASS: liveness = the floor fields change when the rate table changes (unit test) and appear in the next real verdict |
| V. Lookahead-clean is not realistic | PASS: FR-004 judges the floor on the most realistic simulation (1-minute detail) and net of venue costs; binance.us books are marked PROVISIONAL until the live cost gate |
| VI-IX (tuning, cheap validation, one space, orthogonality) | n/a |
| X. Structural fixes, no per-pair code | PASS: nothing pair-specific |
| XI. No leakage | PASS: cash is a benchmark of the same days, not an input to any strategy decision |
| Repository boundary / custom code location | PASS: all files under `user_data/strategies` |
| Framework stays strategy-agnostic | PASS: nothing under `Framework/` |
| Staging / commit to master | PASS: path-limited commits |
| Quality gate 6 (trade count reported) | PASS: zero-trade halves floor as NOT MET and the trade count is shown |

No violations; Complexity Tracking not needed.

## Project Structure

### Documentation (this feature)

```text
specs/077-cash-hurdle-goals/
├── spec.md
├── plan.md              # this file
├── research.md          # Phase 0
├── data-model.md        # Phase 1
├── quickstart.md        # Phase 1
├── contracts/
│   └── cash-api.md      # Python functions + CLI subcommands
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root = user_data/strategies)

```text
research/cash_hurdle/
├── __init__.py
├── cash.py              # rates(), period_cash(), floor(), add_floor(), restate CLI
├── dtb3_raw.csv         # FRED DTB3 as fetched (2021-01-04 .. 2026-12-14)
├── dtb3.json            # manifest: source, series, fetched, coverage, sha256
├── out/restatement.json # candidates vs the floor
└── tests/test_cash.py

research/kraken_maker/mk.py, m1.py     # verdicts gain "cash_floor" (add_floor)
.claude/skills/record-result/SKILL.md  # step 2/6: report excess over cash + floor
docs/RESEARCH_LOG.md                   # reading guide: the four goals
docs/plan-page.html → docs/PLAN.md     # goals section + candidate floor status
(memory) user_return_benchmark.md      # goals restated, 2026-12-02 version marked replaced
```

**Structure Decision**: one research module beside the other study folders, called by the verdict scripts that already
produce %/yr per half. Other verdict scripts adopt it when next used (the skill step makes the report mandatory).

## Complexity Tracking

None.
