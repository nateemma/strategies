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
(research.md R8). M1/M2 showed it immaterial and constitution 1.2.0 permits it; analyze also found a warm-up mismatch the check
measures (Constitution Check).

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
| XI (no leakage, 1.2.0) | PASS | shared fixed input scaler permitted and measured; other shared fitted artefacts void (below) |
| Repo constraints | PASS | code under `user_data/strategies/research/model_check`; `.venv`; no Framework strategy code; explicit staging |

**XI (resolved; constitution 1.2.0 ratified 2026-11-17, commit 16104ed3).** Baselines comply (fitted per fold,
training span only, purge ≥ horizon). The model under test uses a shared `saved_data/main_scaler.pkl`, a fixed
input-only RobustScaler on 6 of 24 inputs, applied identically live, now with a recorded fit-span file. M1
(`research/model_check/scaler_shift.json`) and the pre-registered M2 f08 retrain (`verdict_scaler.json`, IMMATERIAL:
prediction rank correlation 0.98, rank-IC difference CI [−0.010, +0.003], book difference CI [−172, +54]) are the
evidence for the amendment (`xi_amendment.md`). The check therefore: permits a shared fixed input scaler, reports the
per-fold shift, flags SHORT_HISTORY folds (largest centre shift > 0.05 IQR: f00–f02 for tgt_raw16), and voids any
other shared fitted artefact (FR-016/016a). Cards are not labelled provisional.

**Warm-up parity (found by /speckit-analyze, F2).** NNPredict tgt_raw16 runs with `startup_candle_count = 64` while its
raw8 inputs are causally z-scored over up to 2,880 bars (min 96). Inference and backtests therefore see raw8 = 0 for
the first ~32 bars of each fold and shorter-window z-scores for ~30 days, unlike training. The check measures this
(FR-016b) and replays with the full pass's load start (FR-014). A separate sensitivity measurement (M3, task T022d)
re-runs the f08 inference and bwv book with a 4,096-bar warm-up (the 039 REVX pattern, `MODEL_TRAINED_WITH` pinning
the training warm-up so the weights are reused) and reports the difference; it is pre-registered before it runs.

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
├── preregistration.json     # pass bar 057-v1, eras per model, thresholds (committed before the first predict)
├── scaler_shift.py          # M1: per-fold scaler refit vs the global (-> scaler_shift.json)
├── build_scaler.py          # M2: f08 per-fold scaler, classes, plans, --run
├── judge_scaler.py          # M2 verdict (-> verdict_scaler.json); preregistration_scaler.json
├── build_warmup.py          # M3: 4,096-bar warm-up f08 inference + bwv book (preregistration_warmup.json)
├── judge_warmup.py          # M3 verdict (-> verdict_warmup.json)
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
3. M1/M2 done (XI ratified); M3 warm-up sensitivity; pre-registration (pass bar, eras, treatments) committed; then the tgt_raw16 card.
4. Guide + worked example adapter (SC-005/006).
5. Optional: NNNC (cs_aro model) and NNMT_LR_RI cards as diagnostics.

## Complexity Tracking

| Violation | Why needed | Simpler alternative rejected because |
|---|---|---|
| none | XI resolved by the 1.2.0 amendment | — |
