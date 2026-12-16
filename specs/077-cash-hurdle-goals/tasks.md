---
description: "Tasks for 077 cash-hurdle goals"
---

# Tasks: Cash-Hurdle Return Goals

**Input**: `specs/077-cash-hurdle-goals/` (spec.md, plan.md, research.md, data-model.md, contracts/cash-api.md, quickstart.md)

**Tests**: included — plan.md names unit tests for the period-cash and floor arithmetic (SC-003, FR-009).

**Paths**: relative to `user_data/strategies`. Run Python as `PYTHONPATH=.:evaluation ../../.venv/bin/python`.

## Phase 1: Setup

- [x] T001 Create `research/cash_hurdle/__init__.py`, `research/cash_hurdle/tests/__init__.py` and `research/cash_hurdle/out/` (rates already in `research/cash_hurdle/dtb3_raw.csv`, committed e4512fc9)

## Phase 2: Foundational (blocks every story)

- [x] T002 Implement `rates()` in `research/cash_hurdle/cash.py`: read `dtb3_raw.csv`, coerce blanks to missing, reindex to every calendar day from the first to the last published date, carry the last published rate forward ("blanks and non-business days take the last published rate")
- [x] T003 Implement `cash_pct(start, end)` and `CoverageError` in `research/cash_hurdle/cash.py`: mean daily rate over calendar days `[start, end)`; "a period ending after `last` is refused (FR-009)", and one starting before the first date
- [x] T004 Implement `half_periods()` and `fold_period(plan_id, fold_id)` in `research/cash_hurdle/cash.py`, reading test_start / test_end from `evaluation/folds/plan_kn_cs_aro_g03.json` (early = f00..f07, late = f08..f14; end exclusive)
- [x] T005 Implement the `manifest` CLI in `research/cash_hurdle/cash.py` writing `research/cash_hurdle/dtb3.json` (`source`, `series`, `fetched` 2026-12-16, `first`, `last`, `rows`, `blank`, `sha256`)
- [x] T006 [P] Unit tests in `research/cash_hurdle/tests/test_cash.py`: carry-forward over a holiday and a weekend; `cash_pct` of a one-week range equals the hand mean; refusal beyond `last`; `half_periods` dates 2023-01-01..2024-12-21 and 2024-12-21..2026-09-07

**Checkpoint**: `manifest` written; tests pass.

## Phase 3: User Story 1 — every verdict says whether the book beats cash (P1) 🎯 MVP

**Goal**: a `cash_floor` block (per half: book, cash, excess, met; overall met; basis; margin 3.0) beside every verdict's %/yr.
**Independent test**: the E2 1-minute verdict gains the block, checked by hand against `halves`.

- [x] T007 [US1] Implement `MARGIN = 3.0` and `add_floor(book_pct, periods=None, basis="", provisional=None, trades=None)` in `research/cash_hurdle/cash.py` returning the data-model block (`margin_pts`, `basis`, `halves.<h>.book_pct/cash_pct/excess_pts/met`, `met` = all halves, `provisional`, `rates`); a period with 0 trades is NOT MET
- [x] T008 [P] [US1] Unit tests for `add_floor` in `research/cash_hurdle/tests/test_cash.py`: 3.5 / 2.9 excess -> early met, late not, overall NOT MET; exactly 3.0 -> met; zero trades -> not met
- [x] T009 [US1] Implement the `halves` CLI in `research/cash_hurdle/cash.py` printing early / late / f15 cash %/yr (f15 = 2026-09-07..2026-12-06)
- [x] T010 [US1] Add `cash_floor` per book and per seed mean to `verdict()` in `research/kraken_maker/m1.py` (basis "Kraken tiers, 1-minute simulation, 10,000 USD wallet") without changing existing keys; re-run `m1 verdict` and check only the new key changed in `research/kraken_maker/out/verdict_m1.json`
- [x] T011 [US1] Add `cash_floor` per arm/seed and seed mean to `verdict()` in `research/kraken_maker/mk.py` (basis "Kraken tiers, 15-minute candles") for future runs; do NOT rewrite the committed `verdict_part2.json` (FR-010)

**Checkpoint**: US1 complete — `verdict_m1.json` shows the floor for g03 and E2.

## Phase 4: User Story 2 — candidates restated against the floor (P1)

**Goal**: one table of g03, E2, all3k, cs_aro, w_free (both seeds, seed means) vs the floor, every figure traceable.
**Independent test**: `restate` runs from committed files only; each row names its source.

- [x] T012 [US2] Implement `restate` in `research/cash_hurdle/cash.py`: Kraken g03 / E2 from `research/kraken_maker/out/verdict_m1.json` (1-minute, primary) with the 15-minute figures from `verdict_part2.json` reported beside them; binance.us cs_aro (`cs_aro`, `cs_aro_r2`), all3k (`cs_aro_all3k`, `cs_aro_all3k_r2`), w_free (`w_free`) rebuilt with `research.wfilter.judge.trades` as %/yr = sum(profit_abs) / 10,000 / years per half (years from `research.venue_kraken.tiers.YEARS`), provisional "binance.us backtest costs (0.10 % a side); live US costs not yet in (cost gate)"
- [x] T013 [US2] Write `research/cash_hurdle/out/restatement.json` and print a table (candidate, seed, early book/cash/excess, late book/cash/excess, floor) from `restate`
- [x] T014 [US2] Cross-check: g03 / E2 rows equal `verdict_m1.json` `books_pct_per_year_1m`; cs_aro seed-1 early+late %/yr x years reproduces its known 15-fold total (~59.95 pp) within 0.1

**Checkpoint**: restatement committed.

## Phase 5: User Story 3 — goals written once, used everywhere (P2)

**Goal**: identical wording of FLOOR / RISK / AIM / CONSISTENCY in all places; every new verdict reports the floor.
**Independent test**: grep the four places for the goal lines; the skill step names the floor.

- [x] T015 [P] [US3] Rewrite the goals in the reading guide of `docs/RESEARCH_LOG.md` (new "Goals (since 2026-12-16)" block; note it replaces the 2026-12-02 10 %/yr bar) and add a Closed row "077 cash-hurdle goals" with the restatement summary
- [x] T016 [P] [US3] Update the `goals`, `candidates` and `recent` data in `docs/plan-page.html` (floor status per candidate from `restatement.json`), regenerate `docs/PLAN.md` with `python3 scripts/plan_md.py`, republish the plan artifact
- [x] T017 [P] [US3] Update `.claude/skills/record-result/SKILL.md` steps 2 and 7: every verdict reports cash %/yr, excess and FLOOR MET / NOT MET per half (from `cash_floor` or `research.cash_hurdle.cash.add_floor`)
- [x] T018 [US3] Update the working notes: memory `user_return_benchmark.md` (goals restated 2026-12-16; old version marked replaced) and the MEMORY.md index line

## Phase 6: User Story 4 — rates traceable and refreshable (P3)

**Goal**: provenance visible; extending the rates touches only new rows.
**Independent test**: `dtb3.json` shows source and coverage; a period past `last` is refused.

- [x] T019 [US4] Add a `research/cash_hurdle/README.md`: what the rate is, source URL, fetch date, how to extend (re-fetch with permission, re-run `manifest`), the discount-basis note (~0.1 point)

## Phase 7: Polish

- [x] T020 Run quickstart.md steps 1-6 and record results in `specs/077-cash-hurdle-goals/quickstart.md` (append "Validation 2026-12-16")
- [x] T021 Commit path-limited per phase (never `git add -A`); final record-result for 077

## Dependencies

- Phase 2 blocks all stories. US1 (T007) blocks US2 (T012 uses `add_floor`) and US3's plan-page data (T016 needs `restatement.json` from US2).
- US4 is independent after Phase 2.

## Parallel examples

- After T005: T006 (tests) alongside T007.
- After T013: T015, T016, T017 in parallel (different files).

## Implementation strategy

MVP = Phases 1-3 (floor on the newest verdict). Then US2 (restatement, the "where do we stand" answer), US3 (make it
stick), US4 (provenance), polish.
