# Research: 058 forward-label feasibility harness

Phase 0 of [plan.md](plan.md). Sources: two read-only code maps (2026-11-19) of the NNNC training path and of the 057
model-check pipeline, plus `research/clfstudy` (the 018 classifier-study harness). File:line references are to
`user_data/strategies`.

## R1. Reuse the 057 card for all scoring — the harness is a 057 adapter

**Decision**: the harness trains and predicts; scoring, baselines, controls, eras, verdict and card are the 057
pipeline, reached through a new adapter (`flh`) registered in `research/model_check/adapters/__init__.py`.

**Rationale**: the adapter protocol (`core/spec.py:44-68`, plus `pairs`, `model_key`, `trained_label_agreement`
called by `pipeline.py:51,104,112`) is all the core needs; `score` / `card` re-run from stored predictions without
inference (`pipeline.py:117-155`). Every harness cell therefore gets the same metrics, CIs, null / positive controls
and pass bar as the 14 NNNC cards already read, and `compare.py` tabulates them with no change.

**Consequences / adapter obligations**:
- `fold_predictions` returns `date, pair, pred__buy` from the harness's stored per-fold predictions;
  `fold_replay` re-predicts ≥ 200 bars from saved weights (a real liveness check, `pipeline.py:76-78`).
- `trained_label_agreement` must return a float (None is an instrument failure, `verdict.py:31-33`); the harness
  trains on exactly `label()`, so it returns the measured agreement of the training-slice labels vs the full-history
  labels (as nnpredict does), not a constant.
- `spec()`, `model_key()`, `training_records()` are called on every `score`; they read the cell's stored metadata
  (cheap), never rebuild frames.
- Model id = `flh__<cell_hash>__<matrix>`; eras come from a harness pre-registration passed through `Context`'s
  existing `prereg` argument (`pipeline.py:28`), committed before any read (busy.py requires it committed).
- `busy.HEAVY` (`core/busy.py:12`) gains the harness trainer, so 057 `predict` and harness training refuse to overlap.

**Alternatives**: a separate scoring stack (rejected: duplicates 057, loses comparability); running cells through
`run_folds` (rejected: 70–120 min/model, the problem this feature removes).

## R2. Baselines must see the same window → windowed summary columns

**Finding**: 057 baselines fit on the bar's own row of `input_columns` only (`baselines.py:79,91`), no window and no
separate hook. A sequence model at window 64/256 would be compared to one-row baselines — unfair to the baselines,
and exactly the comparison that would overstate depth.

**Decision**: for a cell with window W, the adapter's `frame()` adds a fixed summary set per base input column:
the value at lags {0, 1, 2, 4, 8, …, W/2} plus the rolling mean and standard deviation over W; these summary columns
are the card's `input_columns` (so linear and tree use them). The model still sees the full W × F window. The card
records both (`extra.model_inputs`, `extra.window`). Fixed form, declared up front (FR-009); the same form for every
architecture.

**Alternatives**: flattening the full window into the tree (rejected: 256 × 24 = 6,144 columns, slow and noisy);
one-row baselines (rejected, above).

## R3. Two training modes: production (for the reproduction gate) and harness

**Production mode** reproduces `run_folds` training without freqtrade's backtest loop:
- instantiate the fold's strategy class (`evaluation.fingerprint.load_strategy_class`), build each pair's frame over
  `train_timerange` + 64 startup bars with freqtrade's own loader, `populate_indicators`' steps
  (`BaseNNStrategy.py:1486-1530`: MINIMAL indicators, `add_additional_indicators`, `get_training_labels`), in
  whitelist order (ZEC, XRP, SOL, LINK, NEAR, AAVE, AVAX, LTC, BCH, DOT);
- call the strategy's own `TrainingEngine.train_model(frames, labels, classifier, pair_names)`
  (`TrainingEngine.py:310`) with a classifier whose weight path and checkpoint stem point into the harness's run
  directory (never `saved_data/models`, never a shared `/tmp/<stem>` — `MLXBasePredictor.py:126-129`);
- infer with the strategy's own `scale_dataframe` + `df_to_tensor(method=3)` + `predict` path
  (`BaseNNStrategy.py:1201-1377`), p_buy = softmax column 2.

Everything production does is inherited by construction: global `main_scaler.pkl`, 80/20 chronological per-pair
split with zero-padded window starts, volume>0 row filter on the last bar (train and val), balanced weights → focal
alpha/gamma, Adam 1e-4, clip 1.0, batch 2048, ReduceLROnPlateau 8, early stop 20 on val_mcc, ≤ 100 epochs,
data shuffle fixed at 42, seeds from `MLX_SEED` at import (`MLXBasePredictor.py:33-36`).

**Harness mode** is the instrument for new cells:
- frames from the per-pair full-history cache (R5); labels from the label registry (R6); per-fold RobustScaler fitted
  on the fold's training rows only (Constitution XI) — production's global scaler is not used;
- windows built lazily on each pair's continuous scaled series (real preceding bars as context, as
  `research/clfstudy/windows.py` does), so no zero-padded windows except at a pair's data start;
- purge: a training row t requires t + H < test_start (label horizon inside the training span) — stricter than
  production, which labels the last H bars from a truncated future (`TrainingSignals.py:174-228`);
- validation = last 20% of the training span by time (pooled across pairs), purged by H from the training rows;
- the training loop is the harness's own MLX loop driving the architecture's `create_model` module (R4), so recipe
  knobs are explicit parameters, with the production recipe as its default setting.

**Rationale**: the gate has to compare like with like (production mode vs the 057 cs_tba card); the matrix has to be
leak-clean and controllable (harness mode). Reports record the mode (FR-006).

## R4. Architectures and capacity

**Decision**: architectures come from `ClassifierTypeMLX` (`NNNC/NNNClassifierMLX.py:2654`); the harness uses each
class's `create_model(seq_len, num_features)` module (returns softmax probabilities, optional `extra_loss`,
`MLXClassifierNary.py:350-356`). Capacity sizes are declared per architecture as attribute overrides on a dynamic
subclass — `_LSTMVariantBase.v_width / v_dropout / …` exist already (`:309-331`); width rule
`max(32, 2**bit_length(F-1))` scales with `v_width`. For architectures without size attributes, the size map lists
the constructor attributes to override; an architecture with no declared sizes runs at its default size only.
Registration of an outside architecture = subclass `MLXClassifierNary`, implement `create_model`, register under a
name in the harness registry (no edit to `ClassifierTypeMLX` needed; FR-024/025).

Memory-unsafe types (ROCKET, Mamba, TSMamba; 018: 48–72 GB) are excluded unless a size that fits is declared; a
pre-flight estimate (parameters × batch × window × features) refuses cells over the budget (FR-023).

## R5. Speed: cache frames once, train only

**Finding**: run_folds' 70–120 min is the freqtrade backtest (indicator build per pair per run, backtest pass) plus
training. Training itself (≈ 290k windows × 16 × 24, ~142 batches/epoch at 2048, ≤ 100 epochs) is minutes.

**Decision**: build each input set's per-pair full-history frame once (strategy steps, unscaled) and cache it as
parquet keyed by (input set, code hash); folds slice the cache. Labels are cached per (label, params). Per-fold work
= scaler fit, windowing, training, inference. Calibrate on the first run and record timing per cell (FR-018);
SC-001's 30 min / 6 folds is checked there.

**Alternatives**: reuse 057 `train.parquet` (rejected: it holds one model's inputs and labels, not an input-set cache).

## R6. Labels: the repo's label functions, plus a look-ahead self-test

**Decision**: a registry maps label names to `Framework/TrainingSignals.LabelMethod` functions (forward_mae 0,
triple_barrier 1 with ATR scaling as `NNNC/_atr_barrier_label.py`, risk_adj_future 5, multi_horizon_vote 6,
optimal_signals 9, future_sharpe 10, local_extrema 13), a return-sign label (as mt2drs: sign of
log(close[t+h]/open[t+1]), zero / incomplete → UNKNOWN), and a forward-return regression target. Each registry entry
declares its horizon H (used for purge, fwd_ret, and the card's horizon). The 3-class convention (SELL 0, HOLD 1,
BUY 2) is kept; the card head is `buy` (p_buy vs label == BUY), as for NNNC.

**Look-ahead self-test (FR-007)**: for each label, perturb a synthetic series at bar k and assert labels change only
at bars in [k − H, k] (a label at t may depend on t+1…t+H only). Labels that also read bars before t (indicator
labels) are rejected by the test unless declared as such.

**Note**: `optimal_signals` / `local_extrema` look across a window that may exceed their nominal horizon; the
self-test measures the true reach and the registry records it as H (so the purge uses the real reach).

## R7. Recipe diagnosis on the multi-horizon-vote label

**Known**: production LSTM own-AUC .505 / .498 vs tree .587 / .572, prediction spread median 0.03 (cs_aro 0.27), no
collapse flagged (057 lb_mhv card).

**Decision**: diagnosis first (Constitution VI): per-class label shares per fold, per-class prediction spread,
per-epoch train / val loss and val metric, early-stop epoch, and the class-weight / focal settings actually used.
Then variants, one space at a time (VIII), each on the screening folds against the tree:
1. objective: focal (production) → weighted cross-entropy → unweighted CE;
2. early-stop metric: val_mcc (production) → val loss → val AUC of p_buy;
3. learning rate: 1e-4 → 1e-3, 3e-4;
4. class weighting: balanced → none → buy-vs-rest binary.
Stop at the first variant meeting the bar (own-label AUC within 0.01 of the tree's, both eras); adopt it as the
harness recipe, recorded in every cell. Production mode (the gate) never changes.

**Hypothesis (to be tested, not assumed)**: early stopping on argmax val_mcc is degenerate for a weak, roughly
balanced 3-class label — argmax rarely changes, MCC sits near 0, best epoch ≈ the first, so the network stops before
learning. The 0.03 prediction spread fits this.

## R8. Folds, eras, screening subset

**Decision**: harness folds = cs_tba's plan (`evaluation/folds/plan_cs_tba.json`, f00–f14, 90-day tests); eras as the
057 cards (f00 / f01 excluded, early f02–f07, late f08–f14); f15 and later never used. Screening subset f02 / f04 /
f06 / f08 / f11 / f14 (as 057 group C); a promoted cell is confirmed on f02–f14 (FR-021).

## R9. Determinism and seeds

Production mode: seeds via `MLX_SEED` at import and the fixed shuffle 42; GPU float non-determinism is not covered, so
the gate uses a tolerance (SC-002), not bit-identity — the gate also reports prediction correlation. Harness mode:
the harness seeds `random`, `np.random` and `mx.random` immediately before model construction and before each epoch's
permutation, from the cell's seed, so a cell is reproducible regardless of import order; SC-003 (byte-identical
report) is checked by re-running one cell — if MLX GPU kernels make it non-identical, the report is compared at the
4th decimal and the deviation recorded (spec edge: determinism is measured, not assumed).

## R10. Cross-asset inputs

**Decision**: reuse `NNMT/_xasset_inputs.py` (built for mt2dxa) as the raw8 + cross-asset input set; it computes from
the ten pairs' own feathers (no new data). Detail at implementation.

## R11. Prior art: research/clfstudy

The 018 harness (6.5k lines) has windowing, a registry and a phase runner, but fits its own scaler and weights per
window, uses its own splits and metrics, and judged architectures on the gbb label. Reused where it fits (windowing
approach, config-id resume pattern); not reused as the scorer (R1 replaces its metrics with the 057 card).
