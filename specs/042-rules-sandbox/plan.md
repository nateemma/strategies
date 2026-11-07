# Implementation Plan: Post-Model Rules Sandbox

**Branch**: `042-rules-sandbox` (spec directory; work is committed to master) | **Date**: 2026-11-07 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/042-rules-sandbox/spec.md`

## Summary

Build `research/rules_sandbox/`, which screens post-model rules on fixed per-bar scores with no freqtrade import. It reuses the on-disk signal tables through a committed manifest, walks entries bar by bar in freqtrade's order, exits through `research/exit_coupling/paths.py`, and writes freqtrade-shaped records to a separate root so `judge_one`, `halves`, `risk` and `bootstrap` run with unchanged logic. A pre-registered verification against 11 rows of existing arm pairs rates each rule class VERIFIED or UNVERIFIED. `utils/EntryFramework.py` gains an off-by-default entry-score declaration.

Prior art lowers the risk: `research/nnnc_framework/entries.py::Model.simulate` already reaches 100% recall and precision on ARO's early-half trades (1,420 of 1,420), with 41.94 pp simulated against 42.71 recorded. What it omits (wallet, same-bar order, adds, sizers) is exactly what this feature adds.

## Technical Context

**Language/Version**: Python 3.11+ (the repository's `.venv` at the freqtrade root)

**Primary Dependencies**: numpy and pandas (with pyarrow for parquet); existing `research/exit_coupling/paths.py`, `utils/ExitPolicy.py`, `utils/RegimeState.py` (all freqtrade-free); evaluators `research/nnnc_switches/judge.py`, `evaluation/pool.py`, `bootstrap.py`, `halves.py`, `risk.py`. Freqtrade and MLX are used only by the cache's build step.

**Storage**: Parquet tables stay where they are (ignored). New seed 2 and validation-tail tables, bar snapshots and sandbox output go under `user_data/data/rules_sandbox/`, outside the strategies repo. Committed: `manifest.json`, the book snapshots, `screening_log.jsonl`, one fixture and the pre-registration.

**Testing**: pytest under `research/rules_sandbox/tests/`, passing on a clean checkout from the fixture alone; slower checks that need tables are marked and skip with a stated reason.

**Target Platform**: The user's Apple Silicon machine.

**Project Type**: Research library plus command-line tools.

**Performance Goals**: One rule over 15 folds x 3 seeds on NNMT in at most 10 minutes on cached scores (SC-003).

**Constraints**: No freqtrade import in the replay path; one MLX job at a time; never touch pids 2661 or 41849; `Framework/` untouched; no pair-specific code; existing evaluators' logic unchanged.

**Scale/Scope**: 773 tables (about 7.5 GB), about 2,000 trades per fold-seed at most, 10 to 12 pairs, 15 folds plus four 2022 quarters.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How the design complies | Status |
|---|---|---|
| I Deployment regime | Verdicts stay on the 15-fold early and late split; full-history is not a headline | Pass |
| II Distant era | Confirmation adds descriptive 2022 where models exist; otherwise the result is PROVISIONAL and not a finding (FR-022) | Pass |
| III Learnability is not edge | Screens judge P&L through `judge_one`; no model metric decides anything | Pass |
| IV Live parameters | Liveness counts, INERT flag and null-rule byte identity (FR-013, FR-014) | Pass |
| V Realistic execution | Liquidity cap, quote-volume floor and wallet are modelled; screens never become verdicts | Pass |
| V Lookahead end to end | Every rule must match on truncated and full tables over the overlap before it can screen (FR-033) | Pass |
| VI Diagnose before tuning | Divergences get a named cause; tolerances are frozen first | Pass |
| VII Validate cheaply | The P0 spike replays one fold of cs_aro and of mt2b before the rest is built (R9) | Pass |
| VIII One space at a time | Each screen changes one declared rule | Pass |
| IX Orthogonality | Not applicable: no factor is added here; first uses check it | Pass |
| X No per-pair overrides | Rules take no pair argument for parameters; a test scans for pair literals | Pass |
| XI No leakage | Each fold reads its own tables; thresholds come from validation tails only; screens cannot read past f14 | Pass |
| Gate 1 pinned range | Fold timeranges come from the plans | Pass |
| Gate 2 distant-era window | As II; applies to confirmations, since screens are not findings | Pass |
| Gate 3 execution | As V | Pass |
| Gate 4 liveness | As IV | Pass |
| Gate 5 paired seeds | A delta under 1 pp needs paired runs at further seeds before acceptance (FR-021) | Pass |
| Gate 6 trade counts | Zero-trade folds report no return | Pass |
| Gate 7 scalers | Not applicable: no feature list changes | Pass |
| Framework agnostic | Hook goes in `utils/EntryFramework.py`, values on strategy classes | Pass |
| Parameter merge | No parameter dictionary is redefined | Pass |

**Post-design re-check**: Pass, no exceptions. The evaluators are redirected through module attributes they already expose (R3), so their logic is unchanged.

## Project Structure

### Documentation (this feature)

```text
specs/042-rules-sandbox/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   └── sandbox.md
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code

```text
research/rules_sandbox/
├── BRIEF.md
├── __init__.py
├── manifest.py          # table manifest: build, check, canonical hash (FR-027)
├── cache.py             # score tables, bars, validation tails, provenance (FR-001 to FR-005)
├── snapshot.py          # build step: class settings -> books/*.json (uses freqtrade)
├── books/               # committed book snapshots: exit params, roi, cuts, thresholds, rates
├── books.py             # book declarations and base entry masks (guard chain)
├── rules.py             # rule library: gates, caps, sizers, exits (FR-025)
├── replay.py            # bar-by-bar walk: wallet, slots, adds, exits (FR-008 to FR-010, FR-015)
├── records.py           # freqtrade-shaped records under the sandbox root (FR-011, FR-012)
├── evaluate.py          # runs the evaluators against the sandbox root
├── screen.py            # CLI: screen a rule; log; pass test (FR-013, FR-016, FR-031, FR-032)
├── verify.py            # CLI: verification and class ratings (FR-017 to FR-020, FR-030)
├── verification_preregistration.json   # frozen before the first comparison
├── screen_rule.json     # judge_one's PASS rule, copied unchanged
├── screening_log.jsonl  # append-only (FR-016)
├── manifest.json
├── PROMOTION.md         # confirmation and promotion procedure (FR-021 to FR-023, FR-032)
├── fixtures/            # one committed fold (FR-028)
└── tests/

utils/EntryFramework.py   # ENTRY_SCORE declaration (FR-006)
NNNC/, NNMT/              # strategy classes declare ENTRY_SCORE
.gitignore                # bear2022 tables, corrected comment (FR-029)
```

**Structure Decision**: A single research package, as in `research/exit_coupling` and `research/nnnc_framework`. Only the entry-score hook touches production code.

## Delivery order

1. **Spike (R9):** one fold of w_aro and of mt2b through a minimal walk. Below a 90% trade match, diagnose before building further.
2. **Foundation:** manifest, `.gitignore`, the entry-score declaration, snapshots, cache, fixture. The declaration comes first so snapshots and rules never change after verification.
3. **US1 and US2:** cache and replay, records, evaluators, screen.
4. **US3:** freeze the pre-registration and commit it, score the missing tables, then verify.
5. **US4:** score rules across models and the byte-identical regression.
6. **US5:** promotion procedure, walked on paper with rate cap on mt2b.

**Inference needed** (sequential, one MLX job at a time): ARO seed 2 (15 passes); `sw_aro_gateoff` at startup 4096 (15); startup rows for MT2B seeds 1 and 2 (30) and Y22B (4). Seed-average startup rows come from averaging the two seeds' rows.

## Complexity Tracking

No constitution violations to justify.
