# Implementation Plan: NNMT2 — Binary Move Heads and a Stacked Signal Head

**Branch**: `041-nnmt2-stacked-signal` (spec directory; work is committed to master) | **Date**: 2026-11-01 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/041-nnmt2-stacked-signal/spec.md`

## Summary

Five steps. Nothing is judged on a fit metric.

1. **Generalise the MLX multi-task trainer** (task list and class counts per instance), with a weight-hash
   identity proof on an existing type before anything else changes (R1).
2. **Add `ClassifierTypeMLX.LSTM_HEADS`:** one LSTM per head, with the signal head reading
   stop-gradient p(move) from the five binary heads (R2). Then the `NNMT2Strategy` family class (R3–R5,
   R7) and the concrete `NNMT2_LR_RI` over `NNMT_LR_RI` (R6). Unit tests cover the gradient cut, head
   shapes, labels, class weights and model keys.
3. **Pre-register the sizer arm** `cs_nnmt2` (rules copied from the head-sizer study) **before any NNMT2
   weights exist**. Run the f00 instrument (labels, key, gradient), then train all 15 folds as one
   sequential chain once the vx chain has finished (R8, R11).
4. **Score and judge:** signal tables, two-pass scores, tail threshold picks, backtests, instrument, judge
   against cs_aro and w_aro (R9).
5. **Descriptive diagnostics** (R10). Ablation and seed 2 run only if step 4 is PASS or margin
   INCONCLUSIVE (User Story 4).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)

**Primary Dependencies**: MLX (Apple silicon), freqtrade (upstream, untouched), numpy, pandas, scikit-learn
(the diagnostics' logistic combiner)

**Storage**:
- weights under `saved_data/models/` by model key;
- signal tables in `research/nnnc_framework/signals/`;
- score tables in `user_data/data/head_sizer_nnmt2/` (untracked);
- arm records in `regime/arms/`.

**Testing**: pytest (`NNMT/tests`, run per directory). Instrument scripts with JSON outputs. The
identity proof is a weight-hash comparison.

**Target Platform**: macOS on Apple silicon (MLX). The TF port is out of scope.

**Project Type**: a research strategy family inside the nested `user_data/strategies` repository.

**Performance Goals**: training about 15–35 minutes per fold (7 encoders). Scoring and backtests take
minutes per fold.

**Constraints**:
- one trainer at a time (the vx chain first);
- never touch pid 2661 or the live NNNC bot;
- `Framework/` stays strategy-agnostic, and no pair-specific code;
- parameter dicts merge from the parent;
- NNMT's existing behaviour stays byte-identical.

**Scale/Scope**: 10 pairs, 15 folds (2023–26), 15-minute bars, about 0.35–1.8 M training rows per fold.

## Constitution Check

*Gate: must pass before Phase 0 research; re-checked after Phase 1 design.*

| Principle | Status | How |
|---|---|---|
| I. Deployment regime | PASS | The verdict is split into early and late halves of 2023–26. Full history is not quoted as the headline. |
| II. Distant era | **Exception, recorded** | The harness has one era. Results are PROVISIONAL, nothing is adopted, and the confirmation route is post-2026-09 data or dry-run (as in 032–040). |
| III. Learnability ≠ edge | PASS | MCC is only the training checkpoint monitor (FR-008). Acceptance uses walk-forward P&L via judge_one. |
| IV. Liveness | PASS | Gradient-cut test; label audit; score tables equal to the signal tables; sizer tags checked against scores; a changed trade hash against w_aro is required by judge_one. |
| V. Realistic execution | PASS | cs_aro's backtest (fillable-volume cap, fees) unchanged. |
| VI. Diagnose before tuning | PASS | No hyperparameter is tuned. Weights and k are declared or reused. |
| VII. Cheap gate first | PASS | Stack screen, not-neutral screen and vx stage 0 ran first. The vx stage-2 result is cited. |
| VIII. One space at a time | PASS | One arm. The ablation and seed repeat are gated. |
| IX. Orthogonality | Reported | The diagnostics report the correlation of the signal score with ARO's p_buy and ATR. |
| X. No per-pair code | PASS | All labels and heads are uniform across pairs. |
| XI. No leakage | PASS | Labels read only the loaded training frame. Scalers and class weights are fitted per fold. The tail threshold is picked before the test window. The diagnostics combiner is expanding-window OOF with a 48-bar purge. |
| MLX classifier extension | PASS | A new enum member, model subclass and factory registration in NNMT's existing multi-task factory. The trainer is generalised in place (R1), with no parallel framework. |
| Merge-from-parent | PASS | `HEAD_SPECS`, `_CLASSIFIER_TASK_WEIGHTS` and `_CLASSIFIER_ENTROPY_PENALTY` are merged (`{**Parent.X, …}`). |
| Framework agnostic | PASS | No `Framework/` file changes. The trainer lives in `Predictors/`, the strategy in `NNMT/`. |

The post-design re-check holds: the design adds no new violation.

## Project Structure

### Documentation (this feature)

```text
specs/041-nnmt2-stacked-signal/
├── plan.md              # this file
├── research.md          # R1–R11 decisions
├── data-model.md        # heads, labels, tables, arm
├── quickstart.md        # validation and run guide
├── contracts/
│   └── interfaces.md    # class attributes, classifier type, table columns, CLI
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (nested repository `user_data/strategies/`)

```text
Predictors/MLXClassifierMultiTask.py      # R1: task_names / task_classes / task_target_class instance attrs
NNMT/NNMTClassifierMLX.py                 # R2: _NNMTHeadsLSTMModel, NNMTClassifierMLX_LSTM_Heads, LSTM_HEADS
NNMT/NNMTStrategy.py                      # R4: _task_num_classes hook (returns 3) used by the one-hot step
NNMT/NNMT2Strategy.py                     # R3-R5, R7: the family class
NNMT/NNMT2_LR_RI.py                       # R6: concrete class over NNMT_LR_RI
NNMT/NNMT2_LR_RI_NoStack.py               # R6: ablation twin (User Story 4; trained only if gated)
NNMT/tests/test_nnmt2.py                  # unit tests (gradient cut, shapes, labels, weights, keys)
NNMT/tests/test_multitask_identity.py     # R1 identity proof (golden hash recorded before the change)
research/nnmt2/__init__.py
research/nnmt2/instrument.py              # f00 label / key / gradient audit -> instrument_f00.json
research/nnmt2/diagnostics.py             # R10 -> diagnostics.json
research/nnnc_framework/signals.py        # R8: generic head-probability regex
research/head_sizer/signals.py, pick.py, instrument.py, judge.py   # R9: arm "nnmt2"
research/head_sizer/nnmt2/preregistration.json
NNNC/NNNC_CS_NNMT2.py (+ .json)           # R9 sizer strategy
evaluation/folds/plan_mt2.json, plan_cs_nnmt2.json
```

**Structure Decision**: everything lives in the existing family layout. NNMT2 sits in `NNMT/` (family
directory NNMT), so `run_folds`, `signals.py` and the model-key machinery need no new family plumbing.

## Complexity Tracking

| Violation | Why needed | Simpler alternative rejected because |
|---|---|---|
| Principle II exception (one era) | It's the only harness with 15 folds and every comparator (cs_aro, w_aro) | A distant-era run would need models trained before 2021 on a different pair set. It's recorded as the confirmation route, not a precondition, as in 032–040. |
| Edit to the shared trainer (R1) | 7 heads with mixed class counts can't go through a six-task, 3-class trainer | A copied trainer would be a parallel framework, which the constitution prohibits. The edit is guarded by a weight-hash identity proof. |
