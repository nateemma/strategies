---
description: "Tasks for 058 forward-label feasibility harness"
---

# Tasks: 058 forward-label feasibility harness

**Input**: `specs/058-forward-label-harness/` (plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md)

**Tests**: included — the spec requires synthetic look-ahead tests (FR-007, SC-007), determinism (SC-003) and resume
(SC-005) checks.

**Paths**: relative to `user_data/strategies`. Package `research/flh/`. Run with
`PYTHONPATH=.:evaluation ../../.venv/bin/python`.

**HEAVY** = trains MLX on real data; must not start while the 057 queue (or any run_folds / 057 predict) runs.

## Format: `[ID] [P?] [Story] Description`

## Phase 1: Setup

- [X] T001 Create package skeleton `research/flh/{__init__.py,__main__.py}`, `research/flh/tests/__init__.py`, `research/flh/matrices/`, and add `research/flh/cache/` and `research/flh/runs/*/folds/` to `.gitignore`
- [X] T002 [P] Extend `research/model_check/core/busy.py` HEAVY regex with `research\.flh (cell|repro|diagnose|matrix)` and add `research/flh/busy.py` re-exporting `require_heavy_ok` for flh commands (exit 3 when busy)

---

## Phase 2: Foundational (blocks all stories)

- [X] T003 [P] Implement `research/flh/registry.py`: `register_arch / register_label / register_inputs`, lookups by name (exit 2 on unknown), built-in archs from `ClassifierTypeMLX` with size maps (`s/m/l` → attribute overrides, e.g. `_LSTMVariantBase.v_width`), `memory_class`, exclusions (ROCKET, Mamba, Mamba2, TSMamba) per contracts/architecture.md
- [X] T004 [P] (forward-return REGRESSION target deferred: the trainer is 3-class softmax; class labels only for m1) Implement `research/flh/labels.py`: wrappers over `Framework/TrainingSignals` LabelMethods (multi_horizon_vote 6, risk_adj_future 5, optimal_signals 9, future_sharpe 10, local_extrema 13, forward_mae 0), ATR triple barrier as `NNNC/_atr_barrier_label.py`, `ret_sign` (h param; UNKNOWN for zero/incomplete), `fwd_ret_reg`; each with declared params and horizon; class3 convention SELL 0 / HOLD 1 / BUY 2
- [X] T005 Implement the look-ahead self-test in `research/flh/labels.py` (`selftest(name)`: perturb a synthetic OHLCV series at bar k, measure the set of label bars that change; PASS iff ⊆ [k−H, k] unless `uses_past`; returns measured reach) — depends on T004
- [X] T006 [P] Test `research/flh/tests/test_labels.py`: every registered label passes its self-test; a deliberately leaky label (uses close[t+H+5]) FAILS; ret_sign matches `NNMT/NNMT2_LR_RI_TBA_BT_DIR_RS.signal_labels` on a synthetic frame
- [X] T007 [P] Implement `research/flh/inputs.py`: input sets `aro24` (strategy steps of `NNNC_A_Raw_Open`: MINIMAL indicators + `add_additional_indicators`, its `include_list` columns, unscaled), `raw8` (`add_raw8_features`), `raw8_xa` (raw8 + `NNMT/_xasset_inputs.py`); per-pair full-history frames via freqtrade's `load_pair_history(fill_up_missing=True)`; parquet cache `research/flh/cache/<inputs>__<code_hash>/<pair>.parquet`; causality check by perturbation
- [X] T008 Implement `research/flh/windows.py`: per-fold RobustScaler fitted on training rows only (inf/NaN→0, clip ±10 as production); lazy per-pair windowing on the continuous scaled series (index arrays, no full tensor materialisation for W=256); row roles: train = rows with t+H < val_start, val = last 20% of the training span purged by H from train and with t+H < test_start, test = test window; window-completeness exclusion; optional row filter (volume > 0 on the last bar); counts per pair — depends on T007
- [X] T009 [P] Test `research/flh/tests/test_windows.py`: no training or validation row's label reaches the test window or validation start; window context never crosses a pair or uses zero padding except at data start; scaler statistics equal a RobustScaler fitted on training rows alone
- [X] T010 Implement `research/flh/cells.py`: Cell dataclass, canonical JSON, `cell_hash` (label / input code hashes + harness version), run-dir layout (contracts/cell.md), `is_complete`, Matrix load + deterministic expansion + exclusions — depends on T003
- [X] T011 [P] Test `research/flh/tests/test_cells.py`: hash stable across runs, changes with any field or label param, matrix expansion order and exclusions
- [X] T012a Add an opt-in fallback to the 057 eras lookup (`research/model_check/core/folds.py` / `pipeline.py`): when `prereg["eras"]` has no entry for the model id and the prereg has `default_eras` (fold id → era), use it; a test in `research/model_check/tests/` that a prereg without `default_eras` still refuses (analyze G1)
- [X] T012 Write `research/flh/preregistration.json`: `default_eras` by fold (f00/f01 excluded, f02–f07 early, f08–f14 late), screen folds f02/f04/f06/f08/f11/f14, gate tolerance (AUC ±0.01, inference parity 1e-5), recipe bar (own-AUC within 0.01 of tree both eras), promotion rule (FR-020: return CI > .5, return AUC above same-window linear and tree by point estimate, top decile net > 0, both eras; difference CIs reported, not deciding — analyze A1), pass_bar 057-v1, cost_bp 10; commit it before any harness card exists

**Checkpoint**: registries, labels (self-tested), cached frames, leak-free windows, cell identity.

---

## Phase 3: User Story 1 — score one cell fast (P1) 🎯 MVP

**Goal**: one (label, inputs, window, arch, size, recipe, seed, folds) cell → trained folds → 057 card.
**Independent test**: quickstart step 4.

- [X] T013 [US1] Implement `research/flh/recipe.py`: Recipe dataclass (data-model.md), `production` defaults (focal with alpha from balanced weights and gamma from the max/min ratio as `Predictors/MLXClassifierNary.py:587-611`, Adam 1e-4, plateau 8 ×0.1 floor 1e-6, early stop 20 on val_mcc, ≤100 epochs, batch 2048, clip 1.0), named variants loadable from JSON; class weights computed over present classes only, absent classes weight 0 (2-class labels such as ret_sign have no HOLD; analyze U1)
- [X] T014 [US1] Implement `research/flh/train.py`: build the arch module via `create_model(seq_len, F)` on a size-overridden dynamic subclass; seed `random/np.random/mx.random` from the cell seed before construction and per epoch; training loop with the recipe's objective, weighting, lr schedule, early-stop metric (val_mcc | val_loss | val_auc_buy), best-weight restore, non-finite batch skip; per-epoch curves; save weights to the cell run dir; inference → softmax p_buy; memory pre-flight (exit 6); timing + peak memory — depends on T008, T013
- [X] T015 [US1] Implement the 057 adapter `research/model_check/adapters/flh.py` (+ import in `research/model_check/adapters/__init__.py`): `spec` from stored `cell.json` (task classification, head `buy`, traded_class buy, horizon = label H, input_columns = windowed summary columns per research R2, extra: model inputs, window, recipe, mode); `frame(pair)` = cached inputs + summary columns (lags 0,1,2,4,…,W/2; rolling mean/std over W) + OHLC; `label` = (label == BUY) with UNKNOWN → NaN; `fold_predictions` from stored parquet; `fold_replay` re-predicting ≥200 bars from saved weights; `model_key` = cell_hash + fold weight hash; `trained_label_agreement` measured; `scaler_provenance` = harness mode: per-fold fitted scaler as a non-shared artefact with `fit_end` < test start; production mode: the global `main_scaler` as a `fixed_input_scaler` with its `saved_data/main_scaler.fitspan.json` record (analyze G2); `training_records` from curves (loss_gap, stop_epoch); `warmup` = window
- [X] T016 [US1] Implement `cell` command in `research/flh/__main__.py`: busy check, cache check, train + predict each fold, write `cell.json` / `summary.json`, write the cell's era map into the harness prereg view, run `research.model_check all --adapter flh` with `prereg=research/flh/preregistration.json`, print one summary line — depends on T014, T015
- [X] T017 [P] [US1] Test `research/flh/tests/test_end_to_end.py`: synthetic 3-pair world with a planted learnable label; a tiny MLP cell trains, predicts and produces a 057 report with own-AUC > 0.6, null at chance; rerun gives a report identical to the 4th decimal (SC-003); a 2-class label (no HOLD) trains without error (U1); a fold with a single class in the test window is reported unavailable for AUC, not 0.5 (C2)
- [ ] T018 [US1] HEAVY (covered by T025's first row: the production-recipe cell on the bar label): run quickstart step 4 (multi_horizon_vote, aro24, W16, LSTM_RAW m, production recipe, screen folds); check its tree / linear own-AUCs are consistent with the 057 lb_mhv card on the same folds; record timing vs SC-001

**Checkpoint**: MVP — any cell can be carded in minutes.

---

## Phase 4: User Story 2 — reproduction gate (P1)

**Goal**: prove the harness agrees with run_folds before trusting it. **Independent test**: quickstart step 3.

- [X] T019 [US2] Implement `research/flh/production.py`: for each cs_tba fold, load the fold strategy class, build per-pair frames over `train_timerange` + startup with freqtrade's loader in whitelist order, run the strategy's indicator / label steps, call its `TrainingEngine.train_model(frames, labels, classifier, pair_names)` with weight path and checkpoint stem redirected into `research/flh/runs/repro/<fold>/` (never `saved_data/models`, never a shared `/tmp` stem); inference via the strategy's own scale / tensor / predict path on the test window
- [X] T020 [US2] Implement `research/flh/repro.py` + `repro` command: (a) inference parity — production weights from `saved_data/models` through T019's inference vs the stored 057 cs_tba predictions, max |Δ| ≤ 1e-5 per fold; (b) retrain parity — T019 retrain predictions carded via the flh adapter (production mode), per-era own and return AUC vs the 057 cs_tba card within ±0.01, identical scored-bar set, prediction correlation per fold; write `research/flh/repro.json`, exit 5 on FAIL
- [X] T021 [US2] Make `matrix` and `diagnose` refuse (exit 5) unless `research/flh/repro.json` is PASS for the current harness version — depends on T020
- [ ] T022 [US2] HEAVY: run `repro` on cs_tba f02–f14; if FAIL, diagnose the mismatch (inference first, then data, then training) before any harness reading; commit `repro.json`

**Checkpoint**: the instrument is trusted.

---

## Phase 5: User Story 3 — recipe diagnosis (P1)

**Goal**: an LSTM recipe that learns forward labels as well as the tree. **Independent test**: quickstart step 5.

- [X] T023 [US3] Implement `research/flh/diagnose.py` + command: run the production recipe on the label and write diagnostics first (per-fold class shares, per-class prediction spread, per-epoch train / val loss and metric, best epoch, focal alpha / gamma used); then run declared variants one space at a time from `research/flh/recipes/variants_v1.json` (objective → early-stop metric → lr → class weighting), each vs the same-window tree; stop at the first meeting the recipe bar; write `research/flh/diagnosis/<label>.json` + `.md`
- [X] T024 [US3] Write and commit `research/flh/recipes/variants_v1.json` (the declared variant list, research R7) before running T025
- [ ] T025 [US3] HEAVY: run `diagnose --label multi_horizon_vote --inputs aro24 --window 16`; adopt the passing recipe as `harness-v1` in `research/flh/recipe.py` (or record why none passes and stop for the user's call); commit diagnosis

**Checkpoint**: recipe fixed and recorded.

---

## Phase 6: User Story 4 — matrix and capacity readout (P2)

**Goal**: run label × input × window × arch × size unattended; answer "does depth / context beat the tree?".
**Independent test**: a 2×1×2×2 matrix, interrupted and resumed, no cell trained twice.

- [X] T026 [US4] Implement `research/flh/matrix.py` + `matrix` command: expand, skip complete cells, one cell at a time, busy check between cells, per-cell failure logged and skipped (exit code recorded), `--dry-run` lists cells with estimated time and memory
- [X] T027 [P] [US4] Test `research/flh/tests/test_matrix.py`: resume after a simulated interruption skips complete cells and never retrains; a changed definition is a new cell
- [X] T028 [US4] Implement `research/flh/readout.py` + `table` command: per (label, inputs) group, every arch × size × window next to same-window linear and tree (057 report fields), own-AUC, return AUC, minus-linear / minus-tree CIs, top decile; capacity readout (skill vs size, vs window, with CIs); "unlearnable on these inputs" flag when no model or baseline beats chance on its own target; "does any arch beat the tree in both eras?" per group (SC-006); seed spread shown when a cell has >1 seed (FR-011, analyze C1)
- [X] T029 [US4] Write and commit `research/flh/matrices/m1.json` (≥ 40 cells: labels multi_horizon_vote, triple_barrier_atr, ret_sign h48, future_sharpe (or whichever pass self-test and B+ learnability); inputs aro24 W16, raw8 W16/64/256, raw8_xa W64; archs LSTM_RAW s/m/l, Transformer m/l, TCN m, xLSTM m, MLP m; seed 1; screen folds)
- [ ] T030 [US4] HEAVY: run m1 (interrupt once deliberately and resume, SC-005); generate the table

---

## Phase 7: User Story 5 — pre-registered promotion (P2)

- [X] T031 [US5] Implement `research/flh/promote.py` + command: apply the committed rule per cell (per-era conditions recorded); label output exploratory if the rule's commit is newer than the first m1 report; promoted cells queued for confirmation on all folds (`folds: all`)
- [ ] T032 [US5] Run `promote` on m1; confirm promoted cells on f02–f14 (HEAVY); report promoted / rejected with deciding conditions

---

## Phase 8: User Story 6 — plug-in and docs (P3)

- [X] T033 [P] [US6] Add a worked example architecture `research/flh/examples/tiny_gru.py` registered via `register_arch` without touching the core
- [X] T034 [US6] Write `docs/FLH.md`: what the harness measures and does not, commands, cell / matrix files, registering an architecture / label / input set, the gate, reading the table; link from `docs/MODEL_CHECK.md`
- [X] T035 [P] [US6] Test `research/flh/tests/test_plugin.py`: the example arch registers and runs a synthetic cell

---

## Phase 9: Polish

- [ ] T036 Record results in memory (project_058 file + MEMORY.md line) and `docs/MODEL_CHECK.md` rows for promoted cells
- [ ] T037 Run quickstart.md end to end; mark checklist

## Dependencies & order

- Setup → Foundational (T003–T012) → US1 (T013–T018) → US2 (T019–T022) → US3 (T023–T025) → US4 (T026–T030) → US5 (T031–T032); US6 any time after US1.
- HEAVY tasks (T018, T022, T025, T030, T032) run strictly one at a time and only after the 057 B/B+/C queue finishes; all non-heavy tasks (code + synthetic tests) can proceed while it runs.
- Within US1, the gate (US2) must PASS before any harness number is read as a finding; T018's timing run may precede it (it is instrument calibration, not a finding).

## Parallel opportunities

- T003, T004, T007 (different files) in parallel; T006, T009, T011 tests in parallel once their modules exist.
- T017 alongside T018 prep; T033–T035 alongside US4.

## Implementation strategy

MVP = Phases 1–3 (one card per cell). Then the gate (US2) — nothing is read until it passes — then the recipe (US3),
then the matrix (US4) and promotion (US5). Docs / plug-in example (US6) last.

## Follow-up (user request 2026-11-20)

- [X] T038 After m1 and the 059 study are both complete: check production NNNC's class weighting. The recipe
  diagnosis (research/flh/diagnosis/multi_horizon_vote.md) found class weights were why the LSTM learned nothing
  on mhv (production .501/.507 vs no class weights .611/.581). First a harness cell pair on gbb_path labels (aro24
  W16, production recipe vs harness-v1, screen folds, own and return AUC vs tree); only if harness-v1 clearly wins,
  a run_folds retrain arm with class weights off, carded by 057 and backtested against cs_aro / w_free
  DONE 2026-11-20 (run early, during the m1 pause, user-approved): TIE, no arm. Cells 372198a0f07a (production)
  vs b601072601e2 (harness-v1): own-label AUC .969/.957 vs .970/.957 (tree .967/.956); return AUC .504/.506 vs
  .509/.506 (linear .533/.513, tree .525/.508); top-decile net +53/+27 bp vs +52/+26 bp. On gbb_path the
  production recipe already learns its label (model ≈ tree); the class-weight failure is specific to mhv.
