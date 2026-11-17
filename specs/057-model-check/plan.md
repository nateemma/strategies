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
(research.md R8). The check detects and measures this; how exposed folds are treated needs the user's decision
before the first card (Constitution Check, XI).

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

**XI conflict.** Baselines comply (fitted per fold, training span only, purge ≥ horizon). The model under test does
not: all NNPredict folds share `saved_data/main_scaler.pkl` (fit span unrecorded), which XI says voids model
evaluation results. Strictly applied, every tgt_raw16 card is void, and so are the in-sample NNPredict results of
039–056 (backtests use the same scaler). Options for the user, to be fixed in the pre-registration before the first card:

1. **Report as PROVISIONAL (XI) with written justification** — score exposed folds, label every verdict and score
   PROVISIONAL (XI), and publish the measured exposure (FR-016a). Justification under Governance: the shared scaler
   is a per-column median/IQR affine map; it carries at most two statistics per column from any test window, and
   the card shows how far each fold's inputs would move under a clean refit. Fast; answers the 056 question now.
2. **Void exposed folds** (strict XI) — the check runs, the instrument works, but every NNPredict card is
   "no scorable folds" until the models are retrained with per-fold scalers.
3. **Fix the source, then check** — a separate feature adds per-fold scaler fitting to walk-forward training
   (scaler fitted on the fold's train timerange, stored with the fold's model, recorded in the manifest), retrains
   tgt_raw16 f00–f15 (heavy; hours), then runs the check clean. This also clears XI for future backtests.

Recommendation: 1 now (the exposure measurement is itself the evidence for how much this matters), and 3 queued as
its own feature; 2 is the fallback if the measured shifts are large.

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
3. Pre-registration (pass bar + the user's XI choice) committed; then the tgt_raw16 card (one heavy pass, after 056u).
4. Guide + worked example adapter (SC-005/006).
5. Optional: NNNC (cs_aro model) and NNMT_LR_RI cards as diagnostics.

## Complexity Tracking

| Violation | Why needed | Simpler alternative rejected because |
|---|---|---|
| XI: scoring scaler-exposed NNPredict folds (only if the user picks option 1) | every existing NNPredict model is exposed; strict voiding blocks the check on all of them until a retrain | strict voiding (option 2) gives no information about the model at all; retraining first (option 3) is a separate heavy feature — queued, not skipped |
