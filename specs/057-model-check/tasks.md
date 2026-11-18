---
description: "Task list for 057 model check"
---

# Tasks: 057 model check

**Input**: `specs/057-model-check/` (plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md)

**Tests**: requested by the spec (Story 2 is the instrument itself; quickstart Scenario 1). Synthetic-model tests
are written before the code they test.

**Paths**: relative to `user_data/strategies/`. Code in `research/model_check/`; guide in `docs/MODEL_CHECK.md`.

## Format: `[ID] [P?] [Story] Description`

---

## Phase 1: Setup

- [X] T001 Create package skeleton (`__main__.py` lands with the CLI in T019) `research/model_check/{__init__.py,__main__.py}`, `research/model_check/core/__init__.py`, `research/model_check/adapters/__init__.py`, `research/model_check/tests/__init__.py`; add `research/model_check/runs/` to the nested repo's `.gitignore` except `runs/*/report.json` and `runs/*/card.md`
- [X] T002 [P] Write `research/model_check/tests/conftest.py` with a synthetic model factory: N pairs × M folds of 15m bars, a known target, `pred = a·target + noise` (a and noise configurable), inputs that contain / do not contain the signal, seeded

---

## Phase 2: Foundational (blocks every story)

- [X] T003 `research/model_check/core/spec.py`: `ModelSpec` dataclass (fields per data-model.md, incl. `scaler_provenance`), `Adapter` Protocol exactly as contracts/adapter.md, `register()` / `get_adapter(name)` registry, `model_id()` = `<family>__<class>__<plan>`
- [X] T004 [P] `research/model_check/core/folds.py`: load and validate a fold plan plus any `--extra-plan`s (reuse `evaluation/foldplan.validate_plan`), era tagging read from the pre-registration's `eras.<model_id>` (`early` / `late` judged, `already_read`, `blind`, `excluded`; an undeclared fold refuses), purge cut `test_start − horizon bars`
- [X] T005 [P] `research/model_check/core/stats.py`: rank IC, AUC, balanced accuracy, calendar-day block bootstrap (2,000 draws, seed 1; percentiles as `research/zlema_target/innov.py:ci`), paired-difference CI on shared draws; unit tests in `research/model_check/tests/test_stats.py` (known-answer cases, determinism)
- [X] T006 `research/model_check/core/store.py`: run-directory layout, parquet/JSON writers with stable column order and float formatting (byte-identical reruns), staleness stamp (every fold's model-key hash + adapter version + plan sha; repo commit recorded, not used for staleness) and the state machine `planned → predictions_written → baselines_fitted → scored → judged` (data-model.md)
- [X] T017 `research/model_check/core/scoring.py`: per fold and per era (eras from the pre-registration), both outcomes, model + every baseline: primary metric, balanced accuracy, CIs, `model-minus-<baseline>` paired CIs → `scores.parquet` (moved to Foundational: the US2 instrument tests need it)
- [X] T007 `research/model_check/core/busy.py`: refuse-if-heavy-job check (reuse `research/burst_sizer/run.busy`) and prereg-committed-and-clean check (the 056 `run()` pattern)

**Checkpoint**: core primitives tested; no model family code yet.

---

## Phase 3: User Story 2 — the instrument works (P1) 🎯 build first

**Goal**: prove the check detects skill, reports its absence, and refuses when broken — on synthetic models.

**Independent test**: `pytest research/model_check/tests -q` (quickstart Scenario 1).

### Tests (write first, must fail)

- [X] T008 [P] [US2] `tests/test_instrument.py`: target+noise model → positive control and model above chance; pure-noise model → null at chance and MODEL_FAIL; scorer fed labels shifted by one fold → REFUSED_INSTRUMENT naming the check
- [X] T009 [P] [US2] `tests/test_artefacts.py` (XI 1.2.0): a shared `fixed_input_scaler` with a fit-span record → permitted, per-column shift vs a RobustScaler refit on the training span reported (FR-016a), SHORT_HISTORY when the largest centre shift > 0.05; a shared `other` artefact (e.g. class weights, PCA) or any artefact fitted over the test window → fold VOID, excluded and named
- [X] T010 [P] [US2] `tests/test_replay.py`: replay of the first N test bars with the full pass's load start passes at identical predictions and fails above 1e-5 abs with the fold named; a replay with a shorter load start on a causal-normalised input is shown to differ (guards against the mid-window design)
- [X] T010b [P] [US2] `tests/test_warmup.py`: a synthetic causal input with window W and inference warm-up < W → `short_warmup` bars tagged and skill reported on both subsets (FR-016b)

### Implementation

- [X] T011 [US2] `core/baselines.py`: persistence, linear (ridge α 1 / logistic C 1, standardised on the training span), tree (HistGradientBoosting 200 it, depth 3, lr 0.05, seed 1), null (the model's predictions with calendar days permuted within the fold; see research.md R4 change note), positive control (own target + N(0, (3·sd)²), seed 1, judged against the realised forward return); per-fold fit on the purged training span only; `unavailable:<reason>` on failure (research.md R4)
- [X] T012 [US2] `core/instrument.py`: null_at_chance, positive_control_above_chance (per era), replay_agreement (seeded ≥ 200 bars/fold), label_agreement (≥ 99.5%), fitted-artefact provenance (XI 1.2.0: fixed input scaler permitted + shift table `scaler_exposure.parquet` + SHORT_HISTORY flag; any other shared/test-span artefact → VOID), warm-up parity (FR-016b), collapsed folds (pred sd < 1% of target sd); returns the InstrumentCheck block
- [X] T013 [US2] `core/verdict.py`: pass bar `057-v1` (FR-018) read from `preregistration.json`; REFUSED_INSTRUMENT if any of FR-012–FR-015 fail; VOID folds excluded and named; per-head verdict + conditions (no provisional label: XI 1.2.0)

**Checkpoint**: T008–T010b pass (24 tests; 16/16 synthetic worlds give the right verdict). Implementation note: the null is the model's own predictions day-permuted within each fold, judged two-sided at 0.001 (spec FR-012 change note).

---

## Phase 4: User Story 1 — check one model, get a verdict (P1) 🎯 MVP

**Goal**: one command → `report.json` + `card.md` for NNPredict tgt_raw16.

**Independent test**: quickstart Scenario 2.

### Tests

- [X] T014 [P] [US1] `tests/test_end_to_end.py`: synthetic adapter through `__main__ all` → report matches contracts/report.md keys; second run byte-identical; missing fold weights → exit 2 naming folds; card contains the eligibility sentence (FR-019)

### Implementation

- [X] T015 [US1] `core/predict.py`: the single inference pass: for each fold call `adapter.fold_predictions` (strict, never trains), write `predictions/fNN.parquet`; replay the first `--replay-bars` test bars per fold via `adapter.fold_replay` (same load start and warm-up as the full pass); refuses via T007
- [X] T016 [US1] `core/frames.py`: per-pair TrainingFrame (inputs at the signal bar, own target via `adapter.label`, `fwd_ret = log(close[t+h]/open[t+1])`, state columns from T024), joined onto predictions
- [X] T018 [US1] `core/card.py`: `report.json` (contracts/report.md) + `card.md` (sections in contract order; CIs everywhere; "unavailable" fields; VOID and SHORT_HISTORY folds named, warm-up parity block, re-score wall time; blind/already-read folds in their own block)
- [X] T019 [US1] `__main__.py`: `predict | inputs | score | card | all` with options and exit codes per contracts/cli.md
- [X] T020 [US1] `adapters/nnpredict.py`: `spec()` (regression, head `predict_gain`, horizon `TARGET_H`, inputs = `model_inputs()`), `fold_predictions` / `fold_replay` via `research/nnnc_framework/signals.fold_table` (family NNPredict), `frame` (populated frame + `scale_dataframe()[model_inputs()]`), `label` (class `get_training_labels` on an uninitialised instance; agreement vs `%train_gain`), `scaler_provenance` from `saved_data/models/<key>/manifest.json` (main_scaler hash; `fit_end=None`, shared), `training_records` (R7: parse saved run logs if present, else None), `warmup` (startup_candle_count vs raw8's 2,880-bar normaliser), `ensure_fold_classes` (generate missing untracked `NNP_TGT_RAW16_fNN.py` as run_folds does)
- [X] T021 [US1] Dry run on one fold (f08 only, `--folds f08`): replay and label agreement pass; record runtime for the full pass. Result: replay 210 bars max diff 0.0; f08 rank IC 0.0353 = M2's independent value; label agreement first 0.9941 -> found the adapter read raw feathers (gaps unfilled), fixed to freqtrade's gap-filling loader -> 1.0; one-fold verdict INCOMPLETE (added); re-score 4.9 s/fold
- [X] T022a [US1] M1 scaler shift: `research/model_check/scaler_shift.py` — per fold f00–f15 refit RobustScaler on the pooled training span (FeatureNormalizer cleaning), per-column centre shift / scale ratio vs `saved_data/main_scaler.pkl`, clip shares at ±10 → `research/model_check/scaler_shift.json`
- [X] T022b [US1] M2 one-fold retrain: commit `research/model_check/preregistration_scaler.json` (plan XI decision rule); per-fold scaler for f08 (`NNPredict/_fold_scaler.py` mixin + builder), retrain tgt_raw16 f08 (one heavy job), compare predictions / rank IC / bwv f08 net5 vs the existing f08 → `research/model_check/verdict_scaler.json`
- [X] T022c [US1] M2 IMMATERIAL → Constitution XI 1.2.0 amendment ratified by the user (commit 16104ed3; `specs/057-model-check/xi_amendment.md`); CreateScalers records fit spans; `saved_data/main_scaler.fitspan.json` written (span unrecorded, best match noted)
- [X] T022d [US1] M3 warm-up sensitivity: commit `research/model_check/preregistration_warmup.json` (rule: as M2 — prediction rank corr ≥ 0.8, rank-IC diff CI ∋ 0, bwv f08 book diff CI ∋ 0 → IMMATERIAL), then re-run f08 inference and the bwv f08 book with `startup_candle_count = 4096` and `MODEL_TRAINED_WITH = {'startup_candle_count': 64}` on the existing weights → `research/model_check/verdict_warmup.json`; MATERIAL → a warm-up fix feature for NNPredict before the first card is judged
- [X] T022e [US1] Commit `research/model_check/preregistration.json`: pass bar 057-v1 (FR-018), baseline settings (R4), statistics (R5), cost 10 bp, SHORT_HISTORY threshold 0.05, eras per model (`nnpredict__NNP_TGT_RAW16__tgt_raw16`: f00–f01 excluded, f02–f07 early, f08–f14 late, tgt_raw16_f15/f15 already_read); BEFORE T023
- [X] T023 [US1] Full tgt_raw16 card with `--extra-plan tgt_raw16_f15` (f02–f14 judged, f15 already-read block, f16 untouched): one heavy pass after 056u, nothing else running; commit `runs/nnpredict__NNP_TGT_RAW16__tgt_raw16/{report.json,card.md}`

**Checkpoint**: MVP — the first real card with a verdict.

---

## Phase 5: User Story 3 — where the skill is (P2)

**Independent test**: the tgt_raw16 card's states section answers SC-004.

- [X] T024 [P] [US3] `core/states.py`: registered causal states — `bbw_hi` (bb_width vs trailing 2,880-bar median, `research/atr_sizer/bbw.py` definition), `volreg_on` (`utils.RegimeState.volreg`, C1 = 1.033196702052918, NaN = on); registry so a state is one entry; unavailable states reported, not dropped
- [X] T025 [US3] `core/scoring.py` additions: within-fold deciles pooled per era (gross / net of `--cost-bp`), monotonicity, top-decile net CI; per-state and per-pair skill with CIs; `candidate` view as a separately labelled slice (FR-004)
- [X] T026 [P] [US3] `tests/test_states_deciles.py`: synthetic model with skill only when a state is on → state split shows it, pooled does not hide it; decile monotonicity sign correct
- [X] T027 [US3] Re-score tgt_raw16 (no inference) and add the states/deciles sections to its card; write the 056 label-question answer into `memory/project_055_zlema_oracle.md` addendum (answer: skill positive in low bb_width; follow-up diag_entries.py: the rolling-z model_buy rule selects the worse half of top-decile gbb bars)

---

## Phase 6: User Story 4 — training health (P2)

- [X] T028 [P] [US4] (implemented inside `core/evaluate.py` + `core/instrument.collapsed` rather than a separate health.py) per-fold pred sd + COLLAPSED, calibration slope, loss gap / stop epoch from `adapter.training_records`, seed-to-seed skill difference when `spec.seeds` lists a plan
- [X] T029 [P] [US4] `tests/test_health.py`: constant predictor → COLLAPSED and no skill; missing records → "unavailable"
- [X] T030 [US4] Add training health to the tgt_raw16 card (re-score only)

---

## Phase 7: User Story 5 — a model the repo has never seen (P3)

- [X] T031 [P] [US5] `research/model_check/adapters/example_ridge.py` + `examples/ridge_world.py` (synthetic OHLCV + exogenous `flow`, per-fold ridge models trained by the example itself, plan JSON) + `examples/preregistration_example.json`; core gained one general feature in its own commit (f6238709: --plan accepts a JSON path) (a ridge regressor on a few causal inputs, two short folds, CPU, trains in the fixture only — the check itself still never trains)
- [X] T032 [US5] `docs/MODEL_CHECK.md`: what the check answers and what it does not (Constitution III), run commands, how to read each card section, adding an adapter step by step with the example, XI/scaler provenance requirements for adapters
- [X] T033 [US5] `tests/test_example_adapter.py`: example adapter produces a card; assert no file under `research/model_check/core/` changed (SC-005)
- [X] T034 [US5] Pointer in `AGENT_GUIDE.md` ("before backtesting a new model's arms, run the model check") — guidance only; making it mandatory is a separate constitution amendment

---

## Phase 8: Optional diagnostics + polish

- [X] T035 [P] `adapters/nnnc.py` (classification, traded class buy, `p_buy`; NNNC label methods; scaler provenance) — NNNC strategy research stays suspended
- [X] T036 [P] NNMT adapter (one network scored head by head, `p_<head>_<class>`) — built as `NNMTAdapter` in `adapters/nnnc.py` (shares the NNNC classification path)
- [X] T037 Cards for the cs_aro model and NNMT_LR_RI (one heavy pass each, sequential), committed as report.json + card.md
- [ ] T038 Run quickstart Scenarios 1–4 end to end; record the re-score wall time on the tgt_raw16 card and check it is < 10 min (SC-001); fix discrepancies
- [ ] T038b User acceptance (SC-006, not automatable): the user (or someone who has not read the code) follows `docs/MODEL_CHECK.md` alone to produce the example card; record the outcome in the memory file
- [ ] T039 Memory: new `project_057_model_check.md` (verdicts, the XI scaler finding and the chosen treatment), index line in MEMORY.md; offer the follow-ups (per-fold scaler feature = plan XI option 3; MLX training-history writer, R7)

---

## Dependencies & Execution Order

- Phase 1 → Phase 2 → **US2 (Phase 3)** → **US1 (Phase 4)** → US3 / US4 (independent of each other) → US5 → Phase 8.
- US2 precedes US1: the verdict must not exist before the instrument that can refuse it.
- T022d (M3) and T022e (committed pre-registration) block T023. T023 waits for 056u to finish (one heavy job).
- T027 / T030 re-score only (no inference).

## Parallel opportunities

- T002 with T001; T004 / T005 together after T003.
- T008 / T009 / T010 / T010b together; T014 with T015–T019 in progress.
- T024 / T026, T028 / T029, T031 / T035 / T036 are independent files.

## Implementation strategy

MVP = Phases 1–4: the instrument on synthetic models, then the first real card (tgt_raw16) with a verdict.
Then US3 (the 056 label answer), US4, the guide and example (US5), and the optional NNNC/NNMT diagnostics.
