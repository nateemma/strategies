# Research: NNMT2 — Binary Move Heads and a Stacked Signal Head

Each decision is listed as Decision / Rationale / Alternatives considered. The evidence comes from reading
the code on 2026-11-01.

## R1. Generalise the multi-task trainer instead of adding a second one

**Decision**: Generalise `Predictors/MLXClassifierMultiTask.py` so its task list and per-task class counts
are instance attributes, with defaults equal to today's behaviour:
- `task_names` (default `TASK_NAMES`, the six NNMT tasks);
- `task_classes` (default 3 for every task);
- `task_target_class` (default 2, the class the metrics treat as positive).

Every hard-coded `TASK_NAMES` loop and `3` in the trainer reads these instead:
- `train`: label conversion, the non-finite row filter, class weights, loss functions, entropy
  penalty, the validation metrics and the epoch print line;
- `predict` and `_build_task_loss_fns`.

Two print paths stay:
- **The six NNMT tasks:** today's exact print line.
- **Any other task set:** a generic line listing each task's MCC.

**Rationale**: The constitution's "MLX classifier extension" constraint prohibits parallel frameworks.
The trainer is the only part that cannot handle 7 heads with mixed class counts. The changes are local
and the defaults reproduce today's code path operation for operation.

**Identity proof (before any NNMT2 code):** train an existing multi-task type (`LSTM_RAW`) for 2 epochs
on a fixed synthetic tensor under a fixed seed.
1. Record the weight hash before the change.
2. Make the change.
3. Recompute the hash. It must be identical.

The NNMT test suite (54 tests) must also pass unchanged. Training is deterministic per seed (memory), so
any numerical drift shows.

**Alternatives considered**:
- **A copy of `train()` in a subclass:** about 400 duplicated lines that would drift. It is effectively
  a parallel framework.
- **Encoding binary heads as 3-class with an empty class** (as `NNMT_LR_RI_VX`): rejected by the user
  (FR-003).

## R2. Model: one LSTM per head, and stop-gradient into the signal head

**Decision**: New model `_NNMTHeadsLSTMModel` and classifier `NNMTClassifierMLX_LSTM_Heads`, registered as
`ClassifierTypeMLX.LSTM_HEADS` in `NNMT/NNMTClassifierMLX.py`.

For each head in declaration order:
- an encoder: `LSTM(F → nf)` → last step → `LayerNorm` → `Dropout(0.25)`. This is the `LSTM_RAW`
  trunk, with nf from the same filter rule;
- a decode head: `Linear(in → nf)` → ELU → Dropout → `Linear(nf → n_classes)` → softmax, where `in`
  is nf.

The signal head is different:
- its `in` is `nf + len(signal_inputs)`;
- its input is `concat([h_signal, mx.stop_gradient(p_move)])`, where `p_move` stacks the declared
  binary heads' class-1 probabilities;
- the binary heads are computed first.

The head layout (names, class counts, signal inputs) is passed to the classifier by the strategy
(`HEAD_SPECS`, see R5). The model is built from it, so an ablation twin (no signal inputs) is the same
type with a different declaration.

**Rationale**:
- This is the user's design: no shared pre-LSTM, and stop-gradient.
- `mx.stop_gradient` is the MLX primitive for this.
- Reusing the `LSTM_RAW` trunk and ARO's decode keeps NNMT2 comparable with `NNMT_LR_RI` and ARO.

**Gradient test**: back-propagate the signal loss only.
- The gradients on every binary head's LSTM, LayerNorm and decode parameters must be exactly 0.
- The gradients on the signal head's own parameters must be non-zero.
- Symmetric check: a binary head's loss gives exactly 0 gradient on every other head's parameters.

**Alternatives considered**: a shared trunk, or a shared trunk plus a per-task LSTM (`LSTM_STACK`). The
user declined both.

## R3. Labels

**Decision**: `NNMT2Strategy.get_training_labels(df)` works in three steps.
1. **Call the parent.** NNMT's own `get_training_labels` computes all six NNMT targets and the trading
   label exactly as now (`get_trading_classes` reads the original auxiliary targets).
2. **Keep only the trading label** from the parent's dict.
3. **Add the new labels** on the same rows:
   - **vx8 … vx192:** `NNMT/_vx_labels.vx_label` on the raw high/low/close with `HEAD_SPECS`' k_H, from
     `research/vx_heads/stage0.json`. Classes: 0 = no move, 1 = move. NaN (no future bars) becomes 0.
   - **signal:** `Framework/TrainingSignals.labels_triple_barrier(horizon=48, pt=0.02, sl=0.05,
     min_gain=0.02)` gives buy, and `labels_triple_barrier_sell(horizon=48, pt=0.05, sl=0.02)` gives
     sell. These are 034's TB candidate settings (`research/label_screen/candidates.py`; the 037 cache's
     `label:tb_buy` uses the same buy call). Classes: 2 = buy, 0 = sell, 1 = hold. Sell wins where both
     fire, as in 034.

**Class weights.** `get_class_weights(arr, n_classes)` gives balanced weights over the classes present,
indexed over `n_classes`. It is identical to the parent's when all classes are present (checked in the
vx study).

NNMT also re-derives the weights after windowing in `get_training_class_weights`, and it uses
`bincount(minlength=3)`. That dict is passed to `classifier.train(class_weights=...)`
(`Framework/TrainingEngine.py`), so a binary head would get a 3-element alpha and the loss would fail
on shape. NNMT2 overrides `get_training_class_weights` to size each head's weights by
`_task_num_classes(task)` (analysis finding C1).

**Rationale**: FR-002 (trading label unchanged), FR-003 and FR-004. The labels never read beyond the
loaded frame, so no training label can see a test bar (constitution XI).

**Audit (instrument)**: on f00's training window, for 3 pairs:
- the trading label is identical, row for row, to `NNMT_LR_RI`'s;
- the vx positive rates are within 0.35–0.45;
- the signal buy label equals the 037 cache's `label:tb_buy` on the same bars;
- the sell label equals an independent call of `labels_triple_barrier_sell(horizon=48, pt=0.05,
  sl=0.02)` on the cached OHLC, with the sell-over-buy rule applied;
- the horizon-truncated last 48 bars are excluded from both checks.

## R4. Strategy hooks: minimal and identical by default

**Decision**:
- **`NNMTStrategy` (one change):** the hard-coded `one_hot_encode(..., 3)` in the training-data builder
  becomes `one_hot_encode(..., self._task_num_classes(task))`. The new hook `_task_num_classes` returns
  3 in `NNMTStrategy`. Nothing else in `NNMTStrategy` changes.
- **`NNMT2Strategy` overrides:**
  - `_task_num_classes`, from `HEAD_SPECS`;
  - `get_training_labels` (R3) and `get_class_weights`;
  - `get_predictions`: one generic loop over `HEAD_SPECS`. The trading head goes through NNMT's
    `argmax_with_threshold` exactly as now. Every head's probabilities go into `_head_probs`;
  - `process_predictions`: entries from the trading head only. `apply_task_filters` is forced off, since
    NNMT's filters need regime/profit heads that NNMT2 doesn't have. The legacy `%regime`, `%risk`,
    `%momentum`, `%flow` and `%profit` columns are written as their NEUTRAL classes, so NNMT's
    model-prediction bailout (which reads `%profit` / `%regime`) never fires. A unit test checks the
    bailout returns None;
  - `HEAD_CLASSES`: `vxH → ("nomove", "move")`, `signal → ("sell", "hold", "buy")`.
- **`_write_head_probabilities`** (already generic over `HEAD_CLASSES`) then writes `%p_vx8_move` …
  `%p_signal_buy`.

**Rationale**: FR-001 and FR-012. The NNMT family keeps byte-identical behaviour. Its tests and the 040
records are the regression check.

**Alternatives considered**: generalising `get_predictions` in `NNMTStrategy` itself. It is long and
carries the task-filter logic, and changing it risks NNMT's records.

## R5. Head declaration, task weights, monitor, model key

**Decision**: `NNMT2Strategy` declares the following. All three dicts merge with the parent's, never
redefined wholesale:
- `HEAD_SPECS`: an ordered dict of head name to (n_classes, label source, signal inputs);
- `_CLASSIFIER_TASK_WEIGHTS = {trading: 1.0, signal: 1.0, vx8..vx192: 0.25}`;
- `_CLASSIFIER_ENTROPY_PENALTY` (the parent's `{"trading": 0.5}` is kept; the entropy guard drops it
  only for zero-weight heads).

The trainer normalises task weights over `task_names` only and ignores keys outside it. The merged dict
can therefore carry NNMT's inherited keys (regime … profit, merge-from-parent) without diluting NNMT2's
weights. For NNMT, whose override keys equal `TASK_NAMES`, normalisation is unchanged (finding H3).

`_apply_classifier_overrides` (an NNMT2 override that calls the parent) sets:
- `clf.task_names`, `clf.task_classes` and `clf.task_target_class` (binary heads: 1; trading and
  signal: 2);
- `clf.head_specs`;
- `clf.monitor_key = "val_signal_mcc"`.

**Model key**:
- `MODEL_KEY_ATTRIBUTES += ("HEAD_SPECS",)`; `_CLASSIFIER_TASK_WEIGHTS` is already keyed.
- `MODEL_KEY_METHODS += ("get_training_labels", "get_class_weights", "get_training_class_weights",
  "_task_num_classes")`.
- `classifier_type = LSTM_HEADS` is keyed.

Post-model settings (thresholds, guards, exits, sizer settings) stay out of the key. Tests check:
- NNMT2's key differs from `NNMT_LR_RI`, `NNMT_LR_RI_AH` and `NNMT_LR_RI_VX`;
- two NNMT2 classes differing only in `prediction_threshold` share a key;
- a mainline base (no pinned window) resolves to `mainline/…`.

**Rationale**: FR-007, FR-008 and FR-011. Under separate encoders and stop-gradient, each head's
parameters get gradient only from their own loss. With Adam, the weights mostly scale nothing, so the
defaults are declared, not tuned (spec Assumptions).

## R6. Class layout: a family base plus a concrete class over NNMT_LR_RI

**Decision**:
- **`NNMT/NNMT2Strategy.py`:** `class NNMT2Strategy(NNMTStrategy)`, the family class holding every R3–R5
  override.
- **`NNMT/NNMT2_LR_RI.py`:** `class NNMT2_LR_RI(NNMT2Strategy, NNMT_LR_RI)` with
  `classifier_type = LSTM_HEADS`.

The MRO puts NNMT2's overrides before `NNMT_LR_RI`'s chain, and `NNMTStrategy` stays last. So the
inputs (24 indicators + raw8, `INPUT_SET = "raw_ind"`), operating point, seq_len, scalers, guards, exits
and 24 h grace are exactly `NNMT_LR_RI`'s. No new include list means no scaler regeneration
(constitution gate 7).

**Ablation twin** (User Story 4): `NNMT2_LR_RI_NoStack(NNMT2_LR_RI)`, whose `HEAD_SPECS` (merged) sets
the signal's inputs to `()`.

**Alternatives considered**: `NNMT2Strategy` as a mixin rather than an `NNMTStrategy` subclass. The spec
names it a variant of `NNMTStrategy`, and the subclass form documents that.

## R7. GAN augmentation must stay off

**Decision**: `NNMT2Strategy` refuses to train (a clear error) when `gan_augment` is on with a
multi-task `gan_type`. `gan_type` defaults to NONE, which is a pass-through, as in `NNMT_LR_RI`.

**Rationale**: the multi-task GANs condition on NNMT's six task names, so they have no embedding for vx
or signal heads. The f00 vx log's "augmented" counts are pass-through counts.

## R8. Signal tables and research plumbing

**Decision**:
- **`research/nnnc_framework/signals.py`:** widen the head-probability regex from the five NNMT heads to
  any `%p_<head>_<class>` (`^%p_([a-z0-9]+)_([a-z]+)$`). Existing NNMT columns are unchanged.
- **Plan:** `evaluation/folds/plan_mt2.json`, via `research.nnmt.build_arms.plan("mt2", "NNMT2_LR_RI",
  …)`, so the 15 windows equal `plan_mt_lr_ri_ah`'s and the fold classes are `MT2_fNN` (family NNMT).
  The tables are `MT2_fNN.parquet`.
- **Weights:** `run_folds` trains each fold, verifies the weights and evaluates the trading head as an
  NNMT arm, which gives a by-product record. Then the signals step tables the 15 test windows.

## R9. The sizer arm reuses research/head_sizer

**Decision**: add arm `nnmt2` to `research/head_sizer`:
- **Scores (`signals.py`):** two-pass `MT2_fNN` tables. Score = `p_signal_buy`. Test rows must equal the
  committed `MT2_fNN` table exactly.
- **Strategy:** `NNNC/NNNC_CS_NNMT2.py` (`NNNC_CS_HGB`'s lookup at `user_data/data/head_sizer_nnmt2`).
- **Plan:** `plan_cs_nnmt2.json`, plus `research/head_sizer/nnmt2/preregistration.json`, committed
  before any NNMT2 weights exist.
- **Pick / verify / instrument / judge:** the existing wrappers, gaining `nnmt2` in their `--arm`
  choices.

**Rationale**: FR-013 and FR-014. The pipeline is proven, including the two-pass warm-up fix and the
XRP gap fix.

## R10. Diagnostics (User Story 3), descriptive only

**Decision**: `research/nnmt2/diagnostics.py` on the 412 early width-book trades:
- **Each vx head:** AUC against its realised label (`_vx_labels` on the 037 cache) and the persistence
  AUC (`past_ratio`), per half on test-window bars.
- **Three scores:** signal `p_signal_buy`, an out-of-fold logistic combiner and ARO's p_buy, scored with
  `research.nnpredict.screen.score` plus `research.nnmt.notneutral_screen.beyond_vol`.
- **The combiner:** the five `p_vx*_move` columns fitted to `label:tb_buy`, using the expanding-window
  OOF and 48-bar purge from `research/nnmt/stack_screen.py`.

**Rationale**: FR-016 and SC-004. All inputs already exist, so no training is needed.

## R11. Scheduling and cost

**Decision**: no NNMT2 training while the vx chain runs. Code, tests and the instrument on synthetic or
cached data are fine meanwhile.

- **Expected cost:** 7 encoders against `NNMT_LR_RI`'s 1. `NNMT_LR_RI_VX` took about 5 minutes on f00.
  NNMT2 is estimated at 15–35 minutes per fold, rising with the window. The 15 folds should take about
  6–9 hours as one sequential chain.
- **Order:** f00 first, with the instrument checked before the other 14 folds run.

**Rationale**: the one-trainer rule (memory: parallel trainers caused OOM and Metal faults).
