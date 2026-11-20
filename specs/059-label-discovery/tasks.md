---
description: "Tasks: 059 forward-label discovery and value screen"
---

# Tasks: Forward-label discovery and value screen

**Input**: `specs/059-label-discovery/` (plan.md, spec.md, research.md, data-model.md, contracts/cli.md, quickstart.md)

**Tests**: included: the spec requires leak checks, positive / null controls and a pre-registered verdict rule
(FR-002, FR-005, FR-011, FR-018); each is a test before it is a result.

Paths are relative to `user_data/strategies/`. Package: `research/fld/`.

## Phase 1: Setup

- [X] T001 Create package skeleton `research/fld/__init__.py`, `research/fld/__main__.py` (argparse stub for the
  commands in contracts/cli.md, exit codes 0/1/2/5), `research/fld/tests/__init__.py`, and add `research/fld/cache/`
  to `.gitignore`
- [X] T002 [P] Light-mode guards in `research/fld/runner.py`: set `OMP_NUM_THREADS=2` / `os.nice(10)` at entry, a
  free-memory floor of 8 GB (refuse with exit 2), and a content-hash cache key helper (code hash of `research/fld/*.py`
  + declared params)

## Phase 2: Foundational (blocks all stories)

- [X] T003 Registry in `research/fld/registry.py`: `register_input_set(name, builder|provider, columns, summary)`,
  `register_label_kind(name, fn, type)`, lookup functions; no pair- or strategy-specific code (FR-004)
- [X] T004 [P] Test `research/fld/tests/test_future.py`: on a synthetic 4,000-bar path every statistic in R2 passes
  the perturbation check; a planted statistic that reads close[t−1] is refused; a window containing a zero-volume
  gap bar is NaN (FR-002, FR-003)
- [X] T005 Future-path statistics in `research/fld/future.py`: `ret_h`, `mfe_h`, `mae_h`, `rv_h`, `rng_h`,
  `bfirst_h_k`, `xs_rank_h` (≥ 6 pairs), `mkt_rel_h` as in research R2; σ_t = trailing 96-bar return std (the only
  declared past quantity); gap rule; `leak_check()` per statistic; cache `cache/future/<hash>/<PAIR>.parquet`
- [X] T006 [P] Test `research/fld/tests/test_inputs.py`: a planted non-causal input column (shift −1) fails the
  causality check; trailing summaries use only bars ≤ t; coverage flags on a set starting mid-fold
- [X] T007 Input-set builders in `research/fld/inputs.py`: wrap `research/flh/inputs.py` Provider/cache for aro24,
  raw8, raw8_xa; trailing summaries (current, mean, change over 16/64/256; PCA-8 per fold for > 40 columns, fitted
  on training rows); coverage per fold (≥ 80% test, ≥ 50% train bars); causality via `flh.inputs.causal_check`
  pattern (FR-005, FR-007)
- [X] T008 Folds, eras and stats glue in `research/fld/runner.py`: screen folds f02/f04/f06/f08/f11/f14 from
  `research/flh/cells.fold_plan` and `research/flh/preregistration.json` `default_eras`; purge (t + h < test start);
  stride-4 training rows; day-block CIs via `research/model_check/core/stats.py`
- [X] T009 Pre-registration `research/fld/preregistration.json` (all fields in data-model.md: folds, eras, stats,
  13 input sets, summary rule, CCA λ = 0.1·trace/p and k = 4, the 60-label grid and states, learners, oracle AUC grid
  {0.50 … 0.70 step 0.02, 0.75, 0.80, 0.90, 1.0} × 20 seeds, valuations, cost 10 bp, coverage thresholds, Holm α =
  0.05, verdict rule, control pass conditions); commit it BEFORE any result exists (FR-012)

**Checkpoint**: statistics and aro24 inputs build with recorded leak checks; pre-registration committed.

## Phase 3: User Story 1 - Is anything predictable beyond volatility? (P1) 🎯 MVP part 1

**Goal**: for an input set, the leading predictable future combinations, raw and volatility-partialled, with CIs,
loadings and return relation.

**Independent test**: `research.fld propose --set aro24` answers "beyond volatility?" within 2 h (SC-001).

- [X] T010 [P] [US1] Test `research/fld/tests/test_propose.py`: on synthetic data the CCA recovers a planted pair
  (input ↔ one future stat) with strength CI above 0; with Y day-block-shuffled it reports chance; partialling a
  planted pure-volatility relation removes it; fold alignment fixes sign flips (FR-011)
- [X] T011 [US1] Regularised CCA in `research/fld/propose.py`: fit on training rows per fold (standardise per fold),
  ridge λ from the pre-registration, k = 4 pairs; out-of-sample canonical scores on test rows; strength and
  `corr(u, ret_48)` per era with day-block CIs; loadings aligned to f02 and stability (FR-008, FR-009)
- [X] T012 [US1] Volatility partialling in `research/fld/propose.py`: training-span OLS of Y on {rv_h, rng_h, |ret_h|},
  residual CCA, "beyond volatility" flag = some pair above chance in both eras (FR-010)
- [X] T013 [US1] Controls command in `research/fld/propose.py` + `__main__.py` `controls`: positive (planted leaky
  column x = 0.2·z(mkt_rel_16) + N(0,1)) and null (day-block shuffle) on aro24; write `results/controls.json`;
  every later command refuses (exit 2) unless controls passed (SC-002)
- [X] T014 [US1] `propose` command writing `results/propose/<set>.json` (data-model.md), and the proposed-label rule
  in `research/fld/labels.py` (tercile split of the training-span distribution of each kept combination)
- [ ] T015 [US1] Run `build --sets aro24`, `controls`, `propose --set aro24`; record the answer and timing in
  `results/propose/aro24.json`; report to the user before Phase 4 results are read

**Checkpoint**: US1 usable on its own (aro24 answer).

## Phase 4: User Story 2 - Does a label pay at the skill we can reach? (P1) 🎯 MVP part 2

**Goal**: per label × input set, achievable skill vs break-even skill and the pre-registered verdict.

**Independent test**: one label on aro24 gets achievable (2 learners, both eras), break-even, verdict.

- [X] T016 [P] [US2] Test `research/fld/tests/test_oracle.py`: degraded score AUC within ±0.005 of target at n =
  50k; perfect score on a planted profitable label has positive value, on a zero-edge label value ≈ −cost (no
  ceiling); non-overlapping entries per pair; break-even interpolation on a hand curve; < 200 events →
  insufficient_events (FR-015–017)
- [X] T017 [P] [US2] Test `research/fld/tests/test_verdict.py`: Holm on hand p-values; the feasibility rule on hand
  cells (early pass + late confirm → feasible; early pass + late fail → not_feasible; no ceiling / insufficient /
  not covered propagate) (FR-018)
- [X] T018 [US2] Label grid in `research/fld/labels.py`: kinds dir_abs, dir_vs_k (0.5, 1), dir_mkt, dir_xs,
  bfirst_k (1, 2), vol_up, range_hit; horizons per research R7; states all / low_bbw (trailing 30-day bottom
  tercile of bb_width) / burst (dymi_period < 14) computed from OHLCV causally; type direction / volatility
- [X] T019 [US2] Achievable skill in `research/fld/skill.py`: per cell and fold, logistic/ridge on per-fold
  RobustScaler inputs and HGB(200, depth 3, lr 0.05) on identical rows; own AUC, return AUC, top-decile net (cost
  10 bp); per-era tables with CIs; cell cache keyed per research R8; `--era early` only reads early folds (FR-013)
- [X] T020 [US2] Degraded oracle in `research/fld/oracle.py`, long-only with y = 1[BUY]: s = d·y + N(0,1) with d = √2·Φ⁻¹(AUC); entry valuation
  (top-q per pair, q = training positive share ≤ 10%, non-overlapping, enter open[t+1], exit at the label's horizon
  or barrier, −10 bp) and width-book valuation (w_free trades from `research/burst_sizer/instrument.trades`, keep or
  double top-half by entry-bar score vs 20 random placebos); break-even AUC with CI; market-relative / cross-sectional labels also
  report the traded bars' market-relative return; no_ceiling / insufficient_events (FR-015–017)
- [X] T021 [US2] Verdict in `research/fld/verdict.py`: one-sided paired bootstrap p (achievable − break-even, best
  learner, early), Holm over all cells, early rule; `verdict --era early` writes `results/verdict_early.json`;
  `--era late` refuses (exit 2) unless that file is committed in git, then confirms: late achievable point ≥ break-even AND learner realised value > 0 (FR-014, FR-018); the
  early-only choice of proposed labels (research R3) is recorded in verdict_early.json
- [X] T022 [US2] Learner-realised value check in `research/fld/verdict.py`: per cell, realised top-decile net
  (direction) or realised width-book filter value (volatility) from the learner's own scores, shown beside the
  AUC comparison (research R6)
- [ ] T023 [US2] Run on aro24 for the full grid early era (`skill --era early --sets aro24`, `oracle`); check one
  cell end to end against hand computation

**Checkpoint**: MVP (US1 + US2) on aro24.

## Phase 5: User Story 3 - Where is the ceiling across our input types? (P2)

**Goal**: the 13-set study with coverage, beyond-volatility answers, verdicts and paired Δ vs price-only.

**Independent test**: `report` lists every set with coverage, proposal answer, feasible labels, paired Δ.

- [X] T024 [P] [US3] Builders in `research/fld/inputs.py` for both32 (Provider `NNNC_NI_B32`), raw16 (Provider of the
  tgt_raw16 NNPredict class), ni_ms_vr / ni_ms_bv / ni_of_trg (`user_data/data/new_inputs/<PAIR>.parquet` columns
  joined to aro24, per `NNNC/_new_inputs.py`)
- [X] T025 [P] [US3] Builders for ind045 (`research/indicator_voi` value columns, de-duplicated by |ρ| > 0.95 PER FOLD on
  that fold's training rows, PCA-8 summaries per fold; Constitution XI), sf049 (`utils/StateFilters` rolling outputs, declared list), dmd050
  (`utils/KoopmanDMD` online outputs, declared list)
- [X] T026 [P] [US3] Builders for np051 (`research/nonprice_gate` regime table, one publication-day lag then forward
  fill; L6 excluded) and depth053 (`research/depth_gate/features.py` D1–D4 and raw depth, 2023-01-01 → 2026-09-07);
  sets whose source files are absent are reported `excluded` with the reason (FR-006)
- [X] T027 [US3] Paired comparison vs price-only in `research/fld/verdict.py`: for each set, aro24 refitted on the
  same covered bars (train and test), paired Δ achievable AUC with day-block CIs (FR-019)
- [ ] T028 [US3] `report` in `research/fld/verdict.py`: ranked feasibility table, per-set block (coverage,
  beyond-volatility, feasible labels, Δ vs price-only, column count), and the named next lever with evidence →
  `results/summary.md` (FR-020, SC-008)
- [ ] T029 [US3] Run the study: `build --sets all`, `propose --set all`, `skill --era early`, `oracle`,
  `verdict --era early` → commit `results/verdict_early.json`; then `skill --era late`, `verdict --era late`,
  `report`; commit results; report to the user

## Phase 6: User Story 4 - Reuse (P3)

- [X] T030 [P] [US4] Test `research/fld/tests/test_registry.py`: register a toy input set and a toy label kind from
  the test module, run build → propose → skill on a 2-pair synthetic dataset, get a complete report without core
  edits; a non-causal toy set and a past-reading toy label are refused (SC-007)
- [X] T031 [US4] `research/fld/README.md`: what it answers, registering an input set and a label kind, commands,
  reading the report, the light-mode rules (FR-023)

## Phase 7: Polish

- [X] T032 `status` command (cells done / todo, coverage, ETA) in `research/fld/__main__.py`
- [ ] T033 Measure SC-006: GPU job per-epoch time with and without the study running (one m1 cell), record in
  `results/timing.json`
- [ ] T034 Update `docs/` index and the project memory with the outcome

## Dependencies

- Phase 1 → Phase 2 → US1 (Phase 3) → US2 (Phase 4) → US3 (Phase 5); US4 (Phase 6) needs Phase 2 only and can run
  after Phase 3 in parallel with Phases 4–5.
- T009 (pre-registration commit) before any run task (T015, T023, T029).
- T013 controls pass before T015 / T023 / T029.
- T021 early verdict committed before any late read (T029 late steps).

## Parallel opportunities

- T004, T006 (tests) in parallel; T010, T016, T017 in parallel; T024, T025, T026 (builders) in parallel; T030 with
  Phase 4–5 work.

## Implementation strategy

MVP = Phases 1–4 on aro24 (answers "beyond volatility?" and gives the first feasibility verdicts). Then Phase 5 adds
the other 12 input sets; Phase 6–7 make it reusable and measured.
