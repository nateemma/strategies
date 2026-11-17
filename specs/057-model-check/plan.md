# Implementation Plan: 057 model check

**Branch**: `master` (nested strategies repo) | **Date**: 2026-11-17 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/057-model-check/spec.md`

## Summary

One command gives any trained walk-forward model a model card: out-of-sample skill per fold and era against its own
target and the realised forward return; the same scores for persistence, linear, tree, null and positive-control
baselines fitted per fold on the same inputs; decile economics; skill by market state and pair; training health;
instrument checks; and one pre-registered verdict (MODEL_PASS / MODEL_FAIL / REFUSED_INSTRUMENT). Predictions come
from one strict inference pass through the existing signal-table machinery; everything after that is CPU scoring on
stored tables. Family specifics live in adapters (NNPredict, NNNC, NNMT, plus a worked example for outside users).

Phase 0 found that every NNPredict fold scales its 24 indicator inputs with one global scaler of unrecorded fit span
(research.md R8). Two measurements (M1 shift size, M2 one-fold retrain) decide whether that matters (Constitution
Check, XI).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)

**Primary Dependencies**: pandas, numpy, scikit-learn (ridge, logistic, HistGradientBoosting, RobustScaler),
scipy (Spearman); freqtrade + MLX only inside the adapters' inference pass

**Storage**: parquet + JSON + markdown under `research/model_check/runs/<MODEL_ID>/`

**Testing**: pytest (`research/model_check/tests/`), synthetic models for the instrument; one real end-to-end card

**Target Platform**: macOS on Apple silicon (development machine); scoring is CPU-only and portable

**Project Type**: research CLI tool + library

**Performance Goals**: re-scoring a model from stored predictions in < 10 min (SC-001); inference pass ≈ one
signals.py pass per fold (~15 folds × 10 pairs)

**Constraints**: never trains (strict model key); one heavy job at a time (refuse if busy); deterministic output;
no strategy- or pair-specific code in the core; no downloads

**Scale/Scope**: ~10 pairs × ~15 folds × ~8,600 test bars/fold ≈ 1.3 M scored rows per model; ~34 inputs

## Constitution Check

*GATE: checked before Phase 0 and again after Phase 1.*

| Principle | Status | How |
|---|---|---|
| I / II (deployment regime; distant eras) | PASS | per-era verdict requires BOTH early and late; blind folds reported separately |
| III (learnability is not edge) | PASS | MODEL_PASS = eligible for arms only; never adopts or accepts a strategy (FR-019) |
| IV (parameters live) | PASS | replay check re-predicts ≥ 200 bars/fold live (FR-014); null / positive controls (FR-012/013) |
| V (realistic execution) | N/A | no trades are simulated; decile net view is descriptive |
| VI (diagnose before tuning) | PASS | the feature IS a diagnostic; states / deciles / health localise failures |
| VII (validate cheaply) | PASS | synthetic-model tests before any MLX run; scoring re-runs without inference |
| VIII (one space at a time) | N/A | nothing tuned; baseline settings pre-registered |
| IX (orthogonality) | N/A | |
| X (structural, not per-pair) | PASS | per-pair results are reported, never used to tailor anything; core is pair-agnostic |
| **XI (no leakage)** | **CONFLICT — user decision needed** | see below |
| Repo constraints | PASS | code under `user_data/strategies/research/model_check`; `.venv`; no Framework strategy code; explicit staging |

**XI conflict (resolved by measurement, user decision 2026-11-17).** Baselines comply (fitted per fold, training
span only, purge ≥ horizon). The model under test does not: all NNPredict folds share `saved_data/main_scaler.pkl`
(RobustScaler on the 24 indicator inputs, fit span unrecorded). Phase 0 checked the other fitted artefacts in the
tgt_raw16 manifest: GAN augmentation off (`GANType.NONE`), PCA off, no class weights (regressor), raw8 inputs causal.
So the only shared fitted artefact is a fixed per-column median/IQR affine map on inputs, applied identically in
training, backtest and live; the network's input weights can absorb any fixed affine map, so it carries no label
information. Its residual effects are the ±10 clip boundary and training conditioning.

Sequence (user decision 2026-11-17: "update the plan and do both measurements"):

1. **M1 — shift size (CPU, descriptive)**: per fold f00–f15, refit a RobustScaler on the pooled pairs' training span
   only (same columns and cleaning as `FeatureNormalizer`: inf→0, NaN→0) and report per column the centre shift
   and scale ratio vs the global scaler (in training-span IQR units), and the share of training- and test-window
   values clipped at ±10 under each.
2. **M2 — one-fold retrain (sensitivity)**: retrain tgt_raw16 f08 with a per-fold scaler fitted on f08's train
   timerange (strategy-level mixin, nothing in Framework), same seed and settings; compare the new and existing f08
   weights on f08's test window: prediction rank correlation, rank IC vs the realised 16-bar return and vs own
   target (paired day-block CI), and the stake-150 bb_width + volreg book (bwv) net5 (paired daily CI).
   Same-seed training is deterministic here, so every difference is the scaler's.
3. **Decision rule** (pre-registered in `research/model_check/preregistration_scaler.json` before M2 runs):
   IMMATERIAL iff prediction rank correlation ≥ 0.8 AND the rank-IC difference CI (vs realised return) contains 0
   AND the bwv f08 net5 difference CI contains 0. IMMATERIAL → propose a Constitution XI amendment (MINOR) allowing
   fixed, input-only, per-column scalers used identically live, with fit span recorded (labels, class weights,
   feature selection, PCA, GAN augmentation still refit per fold); 039–056 results stand. MATERIAL → per-fold scaler
   fitting becomes its own feature and tgt_raw16 f00–f15 are retrained before the first card (old option 3).
4. Until the amendment is ratified, cards carry the PROVISIONAL (XI) label with the M1 table.

*Post-design re-check (after Phase 1)*: unchanged; data-model and contracts carry scaler provenance per fold and
the treatment field, so whichever option is chosen is enforced by the tool, not by convention.

## Project Structure

### Documentation (this feature)

```text
specs/057-model-check/
├── spec.md
├── plan.md              # this file
├── research.md          # Phase 0 (R1–R10, incl. the R8 scaler finding)
├── data-model.md        # Phase 1
├── quickstart.md        # Phase 1
├── contracts/
│   ├── cli.md           # commands, refusals, exit codes
│   ├── adapter.md       # the family adapter interface
│   └── report.md        # report.json schema + card.md sections
├── checklists/requirements.md
└── tasks.md             # Phase 2 (/speckit-tasks)
```

### Source Code (user_data/strategies)

```text
research/model_check/
├── __init__.py
├── __main__.py              # CLI: predict | inputs | score | card | all
├── preregistration.json     # pass bar 057-v1 + XI treatment (committed before the first predict)
├── core/
│   ├── spec.py              # ModelSpec, adapter registry
│   ├── predict.py           # the single inference pass (busy/prereg refusal), replay check
│   ├── frames.py            # TrainingFrame: inputs, target, fwd_ret, states (causal)
│   ├── states.py            # registered state splits (bbw_hi, volreg_on)
│   ├── baselines.py         # persistence, linear, tree, null, positive control (per-fold fit, purge)
│   ├── scoring.py           # rank IC / AUC / BA, deciles, calibration, day-block bootstrap, paired diffs
│   ├── instrument.py        # null / positive control / replay / label agreement / scaler exposure
│   ├── verdict.py           # pass bar 057-v1
│   └── card.py              # report.json + card.md
├── adapters/
│   ├── nnpredict.py         # via signals.fold_table, predict_gain, TARGET_H, model_inputs(), manifests
│   ├── nnnc.py              # p_buy, traded class buy, NNNC label methods
│   ├── nnmt.py              # one model per head
│   └── example_ridge.py     # the guide's worked example (with its tiny strategy)
├── tests/                   # synthetic models: pass / fail / refused / void / determinism
└── runs/<MODEL_ID>/         # predictions/, inputs/, baselines/, scores.parquet, scaler_exposure.parquet, report.json, card.md
docs/MODEL_CHECK.md          # user guide: run, read a card, add an adapter
```

**Structure Decision**: a self-contained research package with a family-agnostic core and per-family adapters
(FR-021); generated `runs/` stay untracked except the committed `report.json` and `card.md` of judged models.

## Phases (for /speckit-tasks)

1. Core + tests on synthetic models (no MLX): scoring, baselines, instrument, verdict, card, determinism.
2. NNPredict adapter + scaler provenance/exposure; dry run on one fold (replay + label agreement).
3. Scaler measurements M1/M2 + decision (XI); pre-registration (pass bar + XI outcome) committed; then the tgt_raw16 card.
4. Guide + worked example adapter (SC-005/006).
5. Optional: NNNC (cs_aro model) and NNMT_LR_RI cards as diagnostics.

## Complexity Tracking

| Violation | Why needed | Simpler alternative rejected because |
|---|---|---|
| XI: scoring scaler-exposed NNPredict folds as PROVISIONAL until M1/M2 decide | every existing NNPredict model is exposed; the exposure is an input-only affine map | voiding gives no information; retraining all folds first is only warranted if M2 shows the scaler matters |
