# Research: 057 model check

Phase 0 decisions. Each: Decision / Rationale / Alternatives considered.

## R1. Where predictions come from

**Decision**: the adapters call the existing per-bar signal-table machinery
(`research/nnnc_framework/signals.py:fold_table`), which loads a fold's strategy class in strict model-key mode
(a missing model halts, it never trains), runs `advise_all_indicators` + `advise_entry` over the fold's test window,
and returns the prediction per pair and bar (`predict_gain` for NNPredict, `p_buy` / head probabilities for NNNC /
NNMT). The adapter maps those to `pred__<head>`; `enter_long` becomes the optional `candidate` view.

**Rationale**: one forward pass through the trained weights, already proven for NNNC, NNMT and the 039 NNPredict
ridge; it records predictions on every bar, before any gate decides entries (FR-004).

**Alternatives**: a new inference path calling the predictor directly (rejected: a second path that could diverge
from what the strategy actually sees); reading predictions from backtest sinks (rejected: only candidate bars, and
055 records NNPredict as not available there).

## R2. Weights location

**Decision**: resolved by the strategy itself through the model key (`Framework/ModelKey.py`,
`saved_data/model_index.json`, keyed dirs `saved_data/models/<key>/manifest.json`). The plans' `model_dir` paths
do not exist on disk and are not used.

**Rationale**: the model key is what training and backtests use (030); using it guarantees the same weights.

## R3. Own target and realised forward return

**Decision**: own target = the model class's `get_training_labels` bound on an uninitialised instance (the
`research/model_calibration/collect.py:labels_for` pattern), on the same populated frame. Realised forward return =
log(close[t+h] / open[t+1]) with h = the model's horizon (`TARGET_H` = 16 for tgt_raw16).

**Rationale**: scores the model against what it was trained to predict and against what a trade entered on the
next bar and held h bars would earn. The label-agreement check (FR-015) compares the adapter's label with the
`%train_gain` column the strategy writes.

## R4. Baseline inputs and fitting

**Decision**: baselines use the model's own input columns at the signal bar (the last row of the model's 16-bar
sequence), exactly as the model sees them (`model_inputs()` after `scale_dataframe`). Per fold, fit on bars dated
before `test_start − h` bars (purge ≥ horizon, Constitution XI), from 2021-01-01:
- persistence: log(close[t] / close[t−h]) (regression score; its sign for classification);
- linear: ridge (alpha 1.0) / logistic (C 1.0) on standardised inputs (scaler fitted on the fold's training span);
- tree: histogram gradient boosting, 200 iterations, max depth 3, learning rate 0.05, seed 1;
- null: the model's own test predictions with calendar days permuted within each fold (`day_permute`). Changed during
  implementation: the linear baseline fitted on permuted labels is not a valid chance probe for rank metrics (scale-
  free metrics let its small random coefficients project onto informative inputs; test_instrument showed it
  rejecting chance in a synthetic late era);
- positive control: target + N(0, (3 × sd(target))²), seed 1 (expected rank IC ≈ 0.3).

**Rationale**: the question is "does the network add anything beyond simple models on the same inputs?"; last-bar
inputs keep the baselines cheap and CPU-only. The fixed settings are pre-registered, not tuned.

**Alternatives**: flattened 16-bar sequences for the baselines (rejected for v1: 16× the width; can be an adapter
option later); tuning the baselines per fold (rejected: tuning the comparator changes the bar per model).

## R5. Statistics

**Decision**: rank IC (Spearman) for regressors; AUC for classifiers (traded class vs rest; vs realised return:
AUC of `fwd_ret > 0`); balanced accuracy of the sign for both. Pooled per era over all bars of the era's folds.
CIs: 2,000-draw calendar-day block bootstrap, seed 1 (`research/zlema_target/innov.py:ci` percentiles); paired
differences on the same day draws. Deciles formed within each fold, then pooled. Monotonicity = Spearman of decile
index vs decile mean. Calibration slope = OLS slope of outcome on prediction.

**Rationale**: overlapping horizons make bars dependent; day blocks are the repo standard (045–056).

## R6. State splits

**Decision**: `bbw_hi` = bb_width (4 × std20 / mean20, `research/atr_sizer/bbw.py`) above its trailing 2,880-bar
median (causal). `volreg_on` = `utils.RegimeState.volreg` from the plan's pairs' feathers from 2022-01-01,
on unless < C1 = 1.033196702052918 (as 056q). Both are generic market states, not strategy specifics, and live in a
registered list in the core (adding a state = one entry).

## R7. Training health

**Decision**: from the stored predictions: per-fold prediction sd, COLLAPSED flag when sd < 1% of the target's sd,
calibration slope. Loss gap and early-stop epoch: MLX regressors print per-epoch lines to stdout only and write no
history file (`Predictors/MLXRegressor.py`); the adapter parses them from saved run logs if a log for that fold's
training exists, else "unavailable". No retraining to obtain them (spec assumption). Seed-to-seed: only when the
adapter lists a second-seed plan.

**Alternatives**: adding a history writer to the MLX trainer (deferred: a Framework change that re-keys nothing but
only helps future trainings; offered as a follow-up).

## R8. Scaler provenance (Constitution XI) — FINDING

**Finding (2026-11-17)**: every NNPredict fold, including all 16 tgt_raw16 folds f00–f15, passes its 24 indicator
inputs through one global `saved_data/main_scaler.pkl` (RobustScaler; loaded in `Framework/FeatureNormalizer.py`
364–391, applied 402–412; storage `Framework/BaseStrategy.py:648` is shared by every class). All 16 tgt_raw16
manifests record main_scaler hash `05be2a28486120ed`. Its fit span is not recorded (also noted in
`specs/035-new-input-screen/research.md`), and no fold refits it (`evaluation/run_folds.py` passes only the train
timerange; `Framework/BaseNNStrategy.py:1486–1494` raises if it is missing). The raw8 inputs are normalised
causally (`NNPredict/_inputs.py:causal_norm`) and are NOT exposed. Constitution XI names this exact exposure and
says results produced under it are void.

**Decision for the check**: detect it (adapter `scaler_provenance` from each fold's manifest) and quantify it
(FR-016a: per input column, the global scaler's centre/scale vs a RobustScaler refitted on the fold's training span
only, in units of the training-span scale). Outcome: M1/M2 IMMATERIAL; Constitution XI amended to 1.2.0 (fixed input scaler permitted with recorded fit span). The check reports the shift and flags SHORT_HISTORY folds (largest centre shift > 0.05 IQR).

**Rationale**: a RobustScaler is a fixed per-column affine map (median, IQR); the information it can carry from the
test window is those two numbers per column. The measured shift tells how far each fold's inputs would move under a
clean refit, which is the size of the exposure. It does not make an exposed fold clean: only retraining with
per-fold scalers does, which this check must not do (FR-001).

## R9. Code location and documentation

**Decision**: `research/model_check/` (core, adapters, tests, runs); user guide `docs/MODEL_CHECK.md`; a pointer in
`AGENT_GUIDE.md`. Not under `Framework/` (it is evaluation tooling, not strategy runtime).

## R10. Pass bar pre-registration

**Decision**: `research/model_check/preregistration.json` (pass bar version `057-v1`, the FR-018 clauses, the R4
baseline settings, the R5 statistics, the cost assumption, the XI treatment the user chooses), committed before the
first `predict` run; `predict` refuses unless it is committed and clean (the 056 pattern).

## R11. Replay and warm-up parity (from /speckit-analyze F2)

**Decision**: the replay check re-predicts the first ≥ 200 bars of each fold's test window with the same load start
and `startup_candle_count` as the full pass (a mid-window sub-range would load less history and differ spuriously
through the causal 2,880-bar normaliser). Warm-up parity: per fold, bars whose causal inputs had fewer than the
normaliser's window (2,880) of history are tagged `short_warmup`; skill is reported on them and on the rest.

**Rationale**: tgt_raw16's warm-up is 64 bars (BaseStrategy default) while raw8 needs ≥ 96 to be non-zero and 2,880
for full normalisation; training normalises over the full history. The 039 REVX classes fixed this for their models
with `startup_candle_count = 4096` + `MODEL_TRAINED_WITH = {'startup_candle_count': 64}`.

## R12. Staleness and eras

**Decision**: stored tables are stale when the model-key hash of any fold, the adapter version or the plan sha changes
(not the repository commit, so unrelated commits do not force inference). Eras come from the pre-registration
(per model), with `--extra-plan` adding plans whose folds are tagged as declared there (e.g. tgt_raw16_f15 →
`already_read`).
