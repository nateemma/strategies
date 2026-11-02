---

description: "Task list for 041 NNMT2 (binary move heads + stacked signal head)"
---

# Tasks: NNMT2 — Binary Move Heads and a Stacked Signal Head

**Input**: `specs/041-nnmt2-stacked-signal/`: spec, plan, research R1–R11, data-model, contracts/interfaces.md,
quickstart.

**Tests**: included. The spec requires proofs: the trainer identity (R1), the gradient cut (SC-001), label
equality and model-key distinctness.

**Conventions**:
- All paths are relative to `user_data/strategies/`. Runs happen from the freqtrade root with
  `~/.freqtrade_env` loaded.
- **One trainer at a time.** No NNMT2 training while the vx chain
  (`research/vx_heads`, plan `plan_mt_vx`) runs. Check `ps` for `run_folds` before every training
  task.
- **Never touch pid 2661 or the live NNNC bot.** Stage only named files.
- Every pre-registration is committed BEFORE the results it judges exist.

## Phase 1: Setup

- [X] T001 Create `research/nnmt2/__init__.py` and confirm `NNMT/tests/__init__.py` exists
- [X] T002 Run the NNMT test suite as a baseline (`cd NNMT && pytest tests -q`) and record the pass count and pre-existing failures in `research/nnmt2/baseline_tests.txt`

## Phase 2: Foundational (blocks every story)

- [X] T003 Write `NNMT/tests/test_multitask_identity.py`. On a fixed synthetic tensor (seed 0, 512 × 16 × 32, six one-hot 3-class tasks), it trains `NNMTClassifierMLX_LSTM_Raw` for 2 epochs (max_epochs 2, checkpoint under tmp) and hashes the sorted weights. Run it on the UNCHANGED trainer and store the hash as the golden constant in the test file
- [X] T004 Generalise `Predictors/MLXClassifierMultiTask.py` (research R1):
  - instance attributes `task_names` (default `TASK_NAMES`), `task_classes` (default 3) and `task_target_class` (default 2);
  - every `TASK_NAMES` loop and hard-coded class count in `train`, `predict` and `_build_task_loss_fns` reads them, including `default_alpha`, the `compute_val_metrics` arguments and the label-dict comprehensions;
  - the epoch print keeps the exact current line when `task_names == TASK_NAMES`, and uses a generic per-task MCC line otherwise;
  - `_task_weights()` raises if an override is set and misses a task, and normalises over `task_names` only (extra keys ignored; unchanged for NNMT, whose keys equal `TASK_NAMES`)
- [X] T005 Re-run T003's test (the hash must equal the golden one) and the full NNMT suite (the T002 count must still pass). Record both in `research/nnmt2/baseline_tests.txt`
- [X] T006 Add the hook `NNMTStrategy._task_num_classes(task) -> 3` in `NNMT/NNMTStrategy.py` and use it in place of the hard-coded `3` in both `one_hot_encode` calls of the training-data builder. Re-run the NNMT suite (it must pass unchanged)
- [X] T007 Widen the head-probability regex in `research/nnnc_framework/signals.py` to `^%p_([a-z0-9]+)_([a-z]+)$`. Check that an existing NNMT table (MT_LR_RI_AH f00) regenerates the same columns: compare the column list only, no rebuild needed

## Phase 3: User Story 1 — NNMT2 trains the declared heads, and only those (P1) 🎯 MVP

**Goal**: the model and strategy exist and provably do what they claim (labels, gradient cut, keys).

**Independent test**: `pytest NNMT/tests/test_nnmt2.py` plus `research.nnmt2.instrument --fold f00` with `pass: true`.

### Tests for User Story 1

- [X] T008 [P] [US1] In `NNMT/tests/test_nnmt2.py`, write model tests on synthetic input:
  - output dict keys and shapes follow a `HEAD_SPECS`;
  - **gradient cut:** `value_and_grad` of the signal-head loss alone gives exactly 0 on every vx head's parameters (LSTM, LayerNorm, decode) and non-zero on the signal head's;
  - a vx head's loss gives exactly 0 on every other head;
  - the ablation spec (signal inputs `()`) builds a signal decode with `in = nf`
- [X] T009 [P] [US1] In `NNMT/tests/test_nnmt2.py`, write strategy tests:
  - `HEAD_SPECS` k values equal `research/vx_heads/stage0.json`;
  - `get_class_weights(arr, n)` equals `NNMTStrategy.get_class_weights` on 3-class arrays and returns length 2 for binary heads; `get_training_class_weights` returns, per head, an array of that head's class count (finding C1);
  - `process_predictions` writes the legacy `%regime/%risk/%momentum/%flow/%profit` columns as their neutral classes, and the model-prediction bailout returns None on an underwater trade;
  - `_task_num_classes` follows `HEAD_SPECS`;
  - `_CLASSIFIER_TASK_WEIGHTS` covers every head and includes the merged parent keys;
  - model key: NNMT2_LR_RI's pinned key differs from NNMT_LR_RI's, NNMT_LR_RI_AH's and NNMT_LR_RI_VX's; two classes differing only in `prediction_threshold` share a key; an unpinned NNMT2_LR_RI resolves to `mainline`;
  - GAN refusal: `gan_augment` with a multi-task `gan_type` raises

### Implementation for User Story 1

- [X] T010 [US1] In `NNMT/NNMTClassifierMLX.py`, add `_NNMTHeadsLSTMModel(num_features, num_filters, head_specs)`:
  - per head: an LSTM_RAW-style encoder and `_RawLSTMTaskHead`, generalised to `in_dim` / `n_classes` (a new `_RawLSTMHead` class; the existing `_RawLSTMTaskHead` is left untouched);
  - the signal head takes `concat(h, mx.stop_gradient(stack(p_move)))`, with the binary heads computed first;
  - also add `NNMTClassifierMLX_LSTM_Heads` (with `head_specs` attribute and `create_model`) and `ClassifierTypeMLX.LSTM_HEADS`
- [X] T011 [US1] Create `NNMT/NNMT2Strategy.py` with `class NNMT2Strategy(NNMTStrategy)` (research R3–R5, R7):
  - **declarations:** `HEAD_SPECS` (data-model.md); `_CLASSIFIER_TASK_WEIGHTS` merged from `NNMTStrategy`'s keys (the trainer uses only `task_names`) plus the seven heads; `HEAD_CLASSES`; `MODEL_KEY_ATTRIBUTES`; `MODEL_KEY_METHODS`;
  - **methods:** `get_training_labels` (parent call; keep trading; add vx and signal); `get_class_weights(arr, n_classes)`; `get_training_class_weights` (per-head class count); `_task_num_classes`; `get_predictions` / `process_predictions` (trading-driven entries, `_head_probs` for every head, `apply_task_filters` forced off, legacy task columns neutral); `_apply_classifier_overrides` (super, then task_names / task_classes / task_target_class / head_specs / monitor_key `val_signal_mcc`);
  - **GAN refusal**
- [X] T012 [US1] Create `NNMT/NNMT2_LR_RI.py`: `class NNMT2_LR_RI(NNMT2Strategy, NNMT_LR_RI)` with `classifier_type = ClassifierTypeMLX.LSTM_HEADS`, and an MLX-absent import guard as in `NNMT/NNMT_LR_RI.py`. Then make T008 and T009 pass (`cd NNMT && pytest tests/test_nnmt2.py -q`), plus the whole NNMT suite
- [X] T013 [US1] Write `research/nnmt2/instrument.py` (`--fold f00`), which writes `research/nnmt2/instrument_f00.json`. On f00's training window it loads the first 3 config_wf pairs and runs `populate_indicators` for NNMT2_LR_RI and NNMT_LR_RI. It then checks:
  - trading labels equal, row for row;
  - vx positive rates within 0.35–0.45;
  - signal buy label equal to the 037 cache's `label:tb_buy` on shared bars;
  - signal sell label equal to an independent `labels_triple_barrier_sell(horizon=48, pt=0.05, sl=0.02)` on the cached OHLC, with sell-over-buy applied;
  - the last 48 bars are excluded from both checks, and the overlap count is reported;
  - the model key distinct.
  Run it and commit the JSON

**Checkpoint**: User Story 1's code is done. No training has happened yet.

## Phase 4: User Story 2 — the signal head as the width-book sizer (P1)

**Goal**: one pre-registered verdict for `cs_nnmt2` against cs_aro and w_aro.

**Independent test**: `research/head_sizer/nnmt2/verdicts.json` with an instrument-passing decision.

- [X] T014 [US2] Write `research/head_sizer/nnmt2/preregistration.json`: copy `research/head_sizer/prof/preregistration.json`'s rules, with `arm cs_nnmt2`, `arm_class NNNC_CS_NNMT2`, `dir head_sizer_nnmt2`, the score `p_signal_buy of MT2_fNN`, the head_model `MT2_fNN (plan_mt2, seed 1)`, and the seen_before/label text updated (the late half is blind; the early half was only screened indirectly). COMMIT it before T017
- [X] T015 [P] [US2] Extend `research/head_sizer/signals.py`, `pick.py`, `instrument.py` and `judge.py` with arm `nnmt2`:
  - `--arm` choices gain `nnmt2`;
  - signals: `two_pass("MT2_fNN", "NNMT")`; the test rows must equal `MT2_fNN`'s `p_signal_buy` (max diff ≤ 1e-6); score = `p_signal_buy`
- [X] T016 [P] [US2] Create `NNNC/NNNC_CS_NNMT2.py` and `NNNC/NNNC_CS_NNMT2.json` (the `NNNC_CS_PROF` pattern, at `head_sizer_nnmt2`), plus `evaluation/folds/plan_cs_nnmt2.json` (copied from `plan_cs_prof.json` with no thresholds) and `evaluation/folds/plan_mt2.json` via `research.nnmt.build_arms.plan("mt2", "NNMT2_LR_RI", …)`. Check that the windows equal `plan_mt_lr_ri_ah`'s. Commit T014–T016 together, with the pre-registration committed first or in the same commit before any record
- [X] T017 [US2] **WAIT** until the vx chain has finished (no `run_folds` in `ps`). Then train f00 only: `run_folds --plan plan_mt2.json --folds f00`. Check `/tmp/wf_train_MT2_f00.log` for:
  - 7 task distributions;
  - vx heads with 2 classes;
  - monitor `val_signal_mcc`;
  - no NaN abort.
  Record the training time
- [X] T018 [US2] Train folds f01–f14 as one sequential chain (`run_folds --plan plan_mt2.json`), then build the tables: `signals --models MT2` (from `user_data/strategies`, `PYTHONPATH=.`)
- [X] T019 [US2] For each fold f00–f14: `head_sizer.signals --arm nnmt2`, then `head_sizer.pick --arm nnmt2`, then `--verify`. Stop at the first failure (unscored run starts > 0, tail leak, tag mismatch, or the test-row difference)
- [X] T020 [US2] Run `run_folds --plan plan_cs_nnmt2.json`, then `head_sizer.instrument --arm nnmt2`, then `head_sizer.judge --arm nnmt2`. Commit the instrument and verdict JSONs and the plan with thresholds

**Checkpoint**: one verdict.

## Phase 5: User Story 3 — does the stacking add anything? (P2)

**Goal**: descriptive evidence on the vx heads and the signal head against the OOF combiner and ARO.

**Independent test**: `research/nnmt2/diagnostics.json` covering 5 heads and 3 scores per half.

- [X] T021 [US3] Write `research/nnmt2/diagnostics.py`:
  - per vx head and half: AUC against the realised `vx_label` (037 cache OHLC) and the persistence AUC (`past_ratio`);
  - on the 412 early trades, for `p_signal_buy`, an OOF logistic combiner (the five `p_vx*_move` → `label:tb_buy`, the expanding window and 48-bar purge from `research/nnmt/stack_screen.py`) and ARO: `score()` and `beyond_vol()` metrics, plus Spearman with ARO's p_buy and `atr_pct_roll` (Principle IX);
  - output labelled descriptive.
  Run it after T018 and commit the JSON

## Phase 6: User Story 4 — ablation and seed repeat (P3, gated)

**Goal**: run only if T020 is PASS or margin-INCONCLUSIVE.

- [X] T022 [US4] If gated in: create `NNMT/NNMT2_LR_RI_NoStack.py` (`HEAD_SPECS` merged, signal inputs `()`), `plan_mt2_ns.json`, `plan_cs_nnmt2_ns.json` and the pre-registration `research/head_sizer/nnmt2_ns/preregistration.json` (judged against cs_nnmt2: stacking helps only if the main arm is ahead in both halves). Commit, then train, score and judge as T017–T020. If gated out, record "not run: T020 = FAIL" in the report — **gated out (T020 = FAIL, 2026-11-01): not run**
- [X] T023 [US4] If T020 is PASS: train seed 2 (`run_folds --seed 2`), score, pick and judge under a seed-2 pre-registration. The claim stands only if every half margin against cs_aro is positive on both seeds. Otherwise record "not run" — **not run (T020 = FAIL)**

## Phase 7: Polish

- [X] T024 Write `research/nnmt2/report.md`: instrument, verdict, diagnostics, gated runs and labels (PROVISIONAL / descriptive), citing the vx study's stage-2 result (`research/vx_heads/stage2.json`) per the spec's edge case. Update `NNMT/README.md` (NNMT2 section) and `AGENT_GUIDE.md` (where to find NNMT2)
- [X] T025 Save the outcome to project memory (a new `project_041_nnmt2.md`, plus a pointer in `index_models.md`), with the verdict and the open follow-ups
- [X] T026 Final checks: the NNMT suite passes; both bots are alive (pid 2661, the live NNNC pid); `git status` shows only intended files. Commit

## Dependencies & execution order

- **Phase 1 → Phase 2:** T003 strictly before T004 (golden hash), then T005 and T006.
- **Phase 2 → US1:** T010 → T011 → T012 → T013 (T008/T009 written alongside, passing at T012).
- **US1 → US2:** T014–T016 (T014 committed first), then T017 waits on the vx chain, then T018 → T019 → T020.
- **US3:** after T018 (it needs the tables). Independent of T019–T020.
- **US4:** after T020, conditional.
- **Polish:** last.

## Parallel opportunities

- T008 and T009 (same file, written together, independent of each other).
- T015 and T016 (different files).
- T021 can run alongside T019–T020 (read-only on the tables). It is not a trainer.

## Implementation strategy

- **MVP = User Story 1:** the model exists and is provably correct, with no training.
- Then User Story 2's single pre-registered arm, then the descriptive User Story 3.
- User Story 4 only on a non-FAIL.
