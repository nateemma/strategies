# Tasks: Indicator value-of-information screen on the gbb width book

**Input**: `specs/045-indicator-voi-screen/` (spec, plan, research R0–R10, data-model, contracts/cli.md, quickstart)
**Tests**: synthetic unit tests are included (pre-registered rules must be verified before real data is read).

## Phase 1: Setup

- [X] T001 Create package `research/indicator_voi/` with `__init__.py`, `results/`, `tests/__init__.py`
- [X] T002 Write `research/indicator_voi/common.py`: paths (HERE, RESULTS, PREREG, CACHE via 037 harvest), HORIZON = 24, ERAS/windows/era_of from `research.width_oracle.common`, BPS (5, 15), SEED = 45, N_SHIFTS = 1000, MAX_TRAIN = 80000, `refuse_unless_registered` / `write_json` via `research.leak_oracle.common` pointed at this PREREG

## Phase 2: Foundational

- [X] T003 Write `research/indicator_voi/preregistration.json` with every rule from research R2–R10 verbatim (thresholds 0.20 / 0.90, p99 confirm, p95 stage 3, seeds 45 / 4500+pair, model hyper-parameters, selection rule top 20, instrument tolerances (a) ≥ 0.99, (b) ±2 trades and 1% net5, verdict rule)
- [X] T004 Write `research/indicator_voi/trades.py`: load `cells.trades("off")`, compute `t`, net5/net15, sort by (era, open_date, pair), assign `tid`; refuse (exit 5) if any window missing
- [X] T005 Write pure functions in `research/indicator_voi/stats.py`: `bits(delta, threshold)`, `eligibility(...)`, `choose_direction(net, bit, era_mask)`, `gain(net, keep, era_mask)`, `shift_null(net, bit, eras, shifts, rechoose)` (vectorised over shifts), `percentile_rank`, `balanced_accuracy`
- [X] T006 [P] Tests `research/indicator_voi/tests/test_stats.py`: median threshold ignores P&L; degenerate detection; direction chosen on early only; gain arithmetic; shift null keeps bit counts per era and is reproducible by seed; a planted perfect bit passes p99 and a random bit passes ≤ ~1% of 200 synthetic columns; BA on known confusion matrix

## Phase 3: User Story 1 — value of the future (P1) 🎯 MVP

- [X] T007 [US1] Write `research/indicator_voi/extract.py`: per pair read the 037 cache in column chunks, map trades' t to rows, Δ at t+24 (same pair, data_ok at t and t+24), controls `ctl:fwd_ret` (log close change) and `ctl:placebo` (N(0,1) per bar, seed 4500 + pair index); write `results/trades.feather` (with fwd_ret), `results/deltas.feather`, `results/columns.json` (tag, matched_share per era, threshold, minority_share, eligible, reason)
- [X] T008 [US1] Write `research/indicator_voi/instrument.py`: check (a) cache bit vs 044 census bit (r > log k) on matched census candidates ≥ 0.99; check (b) 044 descriptive split reproduced from cache bits (±2 trades, 1% net5 per half); write `instrument.json`
- [X] T009 [US1] Commit the pre-registration (T003) and package code BEFORE running stage 1 (FR-014)
- [X] T010 [US1] Write `research/indicator_voi/stage1.py`: refuse unless registered and instrument (a, b) ok; for every eligible column + controls compute direction, gains (net5, net15), null p95/p99 and ranks, pass, Spearman with fwd_ret, stratified gain; compute the controls FIRST and record checks (c) positive control passes and (d) placebo fails into `instrument.json` — if either fails, exit 1 without writing any column table (FR-009); write `results/stage1.json` including expected false passes and survivor correlation groups (> 0.95)
- [X] T011 [US1] Run extract → instrument → stage1; record outcomes

## Phase 4: User Story 2 — forecastability beyond persistence (P2)

- [X] T012 [US2] Write `research/indicator_voi/stage2.py`: training-row builder (tradeable gbb candidates, t+24 < test_start, seeded ≤ 80k subsample), persistence logistic for every eligible column × 19 windows, challengers I/N (HGB) for survivors ∪ top 20; per-era BA on matched trades, skill = BA − BA_P; write `results/stage2.json`, `results/forecasts.feather`
- [X] T013 [P] [US2] Test `research/indicator_voi/tests/test_stage2.py`: training rows never have t + 24 bars ≥ test_start; scaler fitted on training rows only; selection = survivors ∪ top 20 excluding controls
- [X] T014 [US2] Run stage 2 (one heavy job; time it)

## Phase 5: User Story 3 — forecast keeps the value (P3)

- [X] T015 [US3] Write `research/indicator_voi/stage3.py`: for each survivor × forecaster, kept half by bit_hat = d, gain per era, shift-null p95 (direction fixed), pass rule R8; write `results/stage3.json`
- [X] T016 [US3] Write `research/indicator_voi/verdict.py`: R10 verdict, stopped_at per top column, rule commit → `results/verdict.json`
- [X] T017 [P] [US3] Test `research/indicator_voi/tests/test_verdict.py`: INSTRUMENT_FAILED precedence; NO_CANDIDATE with no survivors; CANDIDATES only when every era clears max(0, p95)
- [X] T018 [US3] Run stage 3 and verdict

## Phase 6: Polish

- [X] T019 Write `research/indicator_voi/report.py` → `report.md`: summary (verdict; most valuable vs most forecastable lists and why they differ), instrument checks, stage-1 top table with tags and return-proxy, persistence ranking top 25 per era, stage-2/3 tables, caveats (screen, re-sequencing, E0 descriptive, 037 Parameter defaults, multiplicity)
- [X] T020 Write `research/indicator_voi/README.md` (run order, traps)
- [X] T021 Re-run every step and confirm byte-identical results (SC-004), record total wall time (SC-005), confirm `git diff --stat` touches nothing under Framework/ or strategy files (FR-017); run the full test suites (`research/indicator_voi/tests`, `research/width_oracle/tests`, `research/leak_oracle/tests`, `utils/tests`)
- [X] T022 Commit results (stage files explicitly), update memory (`project_045_indicator_voi.md`, MEMORY.md)

## Dependencies

T001–T002 → T003–T006 → T007–T008 → T009 → T010–T011 → T012–T014 → T015–T018 → T019–T022.
US2 and US3 depend on US1's stage-1 output (selection and direction). [P] tests can be written alongside their modules.

## Implementation strategy

MVP = US1 (stage 1 + instrument): it alone answers "whose future is worth knowing". US2's persistence ranking answers the literal "most predictable" question; US3 decides candidates.

## Run notes (2026-11-09)

- SC-004: every step re-run (extract → verdict, stage 2 in `--phase summary` from its checkpoints): all results
  byte-identical. Stage 2's model fits were not re-run (4.8 h); the summary phase keeps the compute run's
  `wall_seconds`.
- SC-005 **missed**: stage 2 took 4.8 h (persistence 4 min; challengers I/N on 235 selection columns 4.7 h);
  everything else < 1 min.
- Tests: 299 passed (indicator_voi, width_oracle, leak_oracle, utils). Nothing under Framework/ or strategy files touched.
- Verdict CANDIDATES [`base:dymi_period`]; its forecast is its present state (persistence BA 0.98, skill 0).
