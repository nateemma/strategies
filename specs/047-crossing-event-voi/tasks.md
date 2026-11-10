# Tasks: 047 crossing-event value-of-information screen

**Input**: spec.md, plan.md, research.md (R1–R12), data-model.md, contracts/cli.md, quickstart.md
**Tests**: requested by the plan (synthetic fixtures for every pure rule), written before the code they test.
**Order constraint**: the live stages (T014 onward) run only after 046 is finished and no freqtrade process runs (R12).

## Phase 1: Setup

- [X] T001 Create the package `research/crossing_voi/` (`__init__.py`, `results/`, `tests/__init__.py`) and `research/crossing_voi/results/.gitignore` (`stage2_parts/`, `*_forecasts.feather` if > 5 MB, else committed).
- [X] T002 `research/crossing_voi/common.py`:
  - paths (045 trade table, 037 cache via `harvest.CACHE`, RESULTS, PREREG);
  - ERAS / CONFIRM / SELECT_ERA imported from 045's `indicator_voi.common`;
  - HORIZONS = (4, 16, 48, 96), SEED = 47, N_SHIFTS = 1000, P_STAGE1 = 0.99, P_STAGE2 = 0.95, MIN_MATCHED = 0.90, BASE_RATE_BOUNDS = (0.10, 0.90), MAX_TRAIN = 80_000, MAX_SURVIVORS = 40, BREAKEVEN_Q = 0..0.5 step 0.025, BREAKEVEN_SEEDS = 200, ALIAS_AGREE = 0.99, NATIVE_AGREE = 0.999;
  - `refusals()` (leak_oracle.common pre-registration gate + pgrep busy check for `freqtrade (backtesting|lookahead-analysis|hyperopt)`).

## Phase 2: Foundational (blocks all stories)

- [X] T003 [P] Tests `research/crossing_voi/tests/test_events.py`:
  - up/down crossing detection with the ≥ tie rule (R2), including a clipped series reaching its threshold;
  - NaN sides break windows;
  - "fires within h" equals brute force on random series;
  - a gap in dates or a not-data_ok bar → undefined.
- [X] T004 [P] Tests `research/crossing_voi/tests/test_zlema.py`: the recurrence matches a hand-computed series, and the truncation test is exact (R4).
- [X] T005 [P] Tests `research/crossing_voi/tests/test_stats.py`:
  - the stratified gain on a toy example (tercile-weighted, per R7);
  - the vectorised stratified shift null equals a per-shift loop;
  - with an independent bit, the stratified p99 pass rate is ≈ 1% (seeded);
  - the break-even interpolation on a synthetic monotone curve.
- [X] T006 `research/crossing_voi/grammar.py`:
  - the fixed list of R3 (40 series + ctl_bbmid) as data: id, family, a, b, extras (R9);
  - `zlema(close, n)` (R4);
  - `series(pair_frame, entry) -> (a − b) ndarray` with ±inf → NaN.
- [X] T007 `research/crossing_voi/events.py` (US1/US2 input; no P&L):
  - build 045's `stage2.Rows` for the trades + candidates;
  - per pair, compute the gap series and the cumulative up/down crossing counts, then for each row and h the bit (R2);
  - also each trade's `fwd_ret_h` from close;
  - the random-control bits per h (R8, seed 4700 + h, per-pair base rate of ctl_bbmid up on candidate bars);
  - alias detection (R5);
  - eligibility (R6);
  - writes `results/events.feather` (trade bits and fwd_ret_h), `results/event_rows.npz` (row-level bits for candidates, for stage 0/2 labels) and `results/events.json` (rows, eligibility, base rates, aliases, counts).
  - Must make T003 pass.
- [X] T008 `research/crossing_voi/stats.py`: `terciles(fwd, era)`, `stratified_gain`, `stratified_shift_null` (vectorised, sharing 045's `shift_index`), `breakeven(q_grid, curves, p95)`. Must make T005 pass.

## Phase 3: User Story 1 — value of knowing each crossing (P1) 🎯 MVP

**Goal**: the stage-1 table with the instrument checks. **Independent test**: `instrument` + `stage1` alone produce instrument.json and stage1.json.

- [X] T009 [US1] `research/crossing_voi/preregistration.json`:
  - rules R2–R12, the grammar list, the seeds, thresholds and controls, and the candidate rule;
  - the 045 trade-table row count and SHA-1 (computed by `events` without P&L statistics);
  - the stage-2 survivor cap;
  - `"date"`, `"label": "SCREEN; NNNC suspended; nothing adopted"`.
- [X] T010 [US1] `research/crossing_voi/instrument.py`: checks (a) native agreement (macd_sig recomputed as macd − macdsignal against macdhist ≥ 99.9% of crossing bars), (b) ZLEMA truncation on 1000 seeded bars per pair, (e) the 045 table hash → `results/instrument.json`; exit 1 on failure.
- [X] T011 [US1] `research/crossing_voi/stage1.py`:
  - per eligible row: the kept side on early; the raw gain per era (net5 and net15); the stratified gain on late and E0;
  - the raw and stratified nulls (shared `shift_u(seed = 47)`); p99s, ranks, stat, pass;
  - controls (c) and (d) first; if they fail, write only the control rows and stop;
  - the expected chance passes (R7);
  - alias groups for survivors (bit agreement over 0.95 on trades) → `results/stage1.json`.
- [X] T012 [P] [US1] `research/crossing_voi/tests/test_stage1.py`: on a synthetic trade table, an event equal to the "net > 0" bit passes raw but fails stratified when the net is a function of fwd_ret only; and a planted beyond-return event passes both.
- [X] T013 [US1] Commit the pre-registration (T009) with the code, before T014 reads any P&L statistic.
- [X] T014 [US1] LIVE (after 046 is done): run `events` → `instrument` → `stage1`; record the numbers in this file.

## Phase 4: User Story 2 — how mechanical is each crossing (P2)

**Independent test**: `stage0` alone writes stage0.json for any event list.

- [X] T015 [P] [US2] `research/crossing_voi/tests/test_stage0.py`:
  - purge: no training row with t + h ≥ test_start, for each h;
  - scaling is fitted on training rows only (045 helper reused);
  - a series whose crossing is fully determined by Δ1 gets BA ≈ 1.
- [X] T016 [US2] `research/crossing_voi/stage0.py`:
  - mechanical features (R9) per event from the cache on Rows;
  - an h-specific `train_rows` (purge t + h);
  - 19 windows × eligible rows with logistic fits (045 `fit_persistence`);
  - BA per era on trades and on candidate bars → `results/stage0.json`, `results/mech_forecasts.feather`; resumable parts.
- [X] T017 [US2] LIVE: run `stage0` and record the wall time and the top-10 mechanical BA per horizon here.

## Phase 5: User Story 3 — does a causal forecast keep the value (P3)

**Independent test**: `stage2` on any survivor list writes stage2.json.

- [X] T018 [P] [US3] `research/crossing_voi/tests/test_stage2.py`: the forecast-split pass rule (> 0 and > p95 in every era), the MECHANICAL / FORECAST labelling precedence, and the break-even on a synthetic flipped bit.
- [X] T019 [US3] `research/crossing_voi/stage2.py`:
  - survivors (cap 40 by stat) plus ctl_bbmid as reference;
  - forecasters: mech (from stage 0), I and N (HGB, 045 `fit_hgb`, 045 `side_features` + mechanical features), parts under `results/stage2_parts/`;
  - the forecast split per era with a p95 shift null (side fixed);
  - the break-even curve (R11) → `results/stage2.json`.
- [X] T020 [US3] `research/crossing_voi/verdict.py`: INSTRUMENT_FAILED / NO_CANDIDATE / CANDIDATES (labelled); `stopped_at` for the top-20 by stat; rule_commit → `results/verdict.json`.
- [X] T021 [US3] LIVE: run `stage2` → `verdict`; record the results here.

## Phase 6: Polish

- [X] T022 `research/crossing_voi/report.py` → `research/crossing_voi/report.md`:
  - a first section answering SC-006's four questions;
  - the instrument; the stage-1 top 20 (raw / stratified / ranks);
  - a mechanical-BA ranking per horizon; survivors vs 045's return-proxy columns (FR-016; analyze A1): for each survivor, the 045 stage-1 row (pass, Spearman with fwd_ret) of its `a` and `b` cache columns, where they exist;
  - forecast splits and break-evens;
  - caveats (screen, re-sequencing as in 046's wallet ceiling, E0 descriptive).
- [X] T023 `research/crossing_voi/README.md` (how to run, outputs, results summary).
- [X] T024 Re-run every stage from the committed inputs and confirm byte-identical result files (SC-004). Run `pytest research/crossing_voi/tests research/indicator_voi/tests`. Confirm `git status` shows no change under Framework/ or any strategy file (FR-017).
- [X] T025 Commit (explicit paths only); update memory `project_047_crossing_event_voi.md` and the MEMORY.md line.

## Dependencies

- **Build:** T001 → T002 → (T003, T004, T005 in parallel) → T006 → T007 → T008 → T009–T012 → **T013 commit** → T014 (needs 046 done) → T015–T017 → T018–T021 → T022–T025.
- **Story independence:** US2 (stage 0) needs only T007, so it can be built in parallel with US1. Its live run waits for T014 so that only one heavy job runs at a time.

## Parallel opportunities

- T003 / T004 / T005 (separate test files);
- T012, T015 and T018 (test files) alongside their stage code.

## Implementation strategy

MVP = US1 (stage 1 + instrument): if no row passes, stages 0 and 2 are still run for the descriptive "which crossings are predictable" answer, but the verdict is NO_CANDIDATE.

## Run notes (2026-11-10)
- **Pre-registration:** 89840f61, amended 2a7e5cfc. The v1 positive control failed (middle-band touch isn't this book's exit); it was replaced by the trade's own fwd_ret(16) bit before any event row was scored.
- **Run times:** events 5 s, instrument ~2 min, stage 1 <1 min, stage 0 155 s, stage 2 282 s. The whole study took about 10 min (SC-005 met).
- **Result:** NO_CANDIDATE. 162 eligible rows; 51 raw passes; 1 survivor (fwr_p09|up|48) with break-even BA 0.67 against 0.55–0.59 achieved.
- **SC-004:** from-scratch recompute identical apart from wall_seconds.
