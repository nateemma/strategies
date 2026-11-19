# Implementation Plan: 058 forward-label feasibility harness

**Branch**: `develop` (nested strategies repo) | **Date**: 2026-11-19 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/058-forward-label-harness/spec.md`

## Summary

A freqtrade-free harness that trains MLX classifiers (any registered architecture, at declared sizes) on cached
per-pair frames for a declared (label, input set, window) cell, predicts each walk-forward fold's test window, and
hands the predictions to the 057 model-check pipeline as a new adapter (`flh`) — so every cell gets the 057 card
(own-label and return AUC, same-window linear / tree baselines, null and positive controls, top decile, eras, CIs)
with no scoring code of its own. Two training modes: **production** (the strategy's own `TrainingEngine.train_model`
on frames built by its own steps; used only for the reproduction gate against the 057 cs_tba card) and **harness**
(per-fold scaling, purged labels, explicit recipe; used for everything else). Before the matrix: the gate must pass,
and a recipe diagnosis on the multi-horizon-vote label must bring the LSTM to the tree's own-label AUC. A resumable
matrix runner, capacity readout and pre-registered promotion rule complete it. Decisions: [research.md](research.md).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)

**Primary Dependencies**: MLX (training / inference), numpy, pandas, scikit-learn (RobustScaler; baselines via 057),
pyarrow; freqtrade only for data loading and the strategy steps used to build frames (no backtest)

**Storage**: parquet frame / label caches under `research/flh/cache/` (git-ignored); per-cell run directories
`research/flh/runs/<cell_hash>/` (weights, predictions, cell.json, timing); 057 card outputs
`research/model_check/runs/flh__<cell_hash>__<matrix>/`; committed matrix declarations and pre-registration under
`research/flh/`

**Testing**: pytest (`research/flh/tests/`): synthetic-series label look-ahead tests, windowing / purge tests,
cell-hash / resume tests, a tiny-MLX end-to-end cell on synthetic data; the reproduction gate on real data

**Target Platform**: macOS, Apple silicon (64 GB), MLX on Metal

**Project Type**: research CLI + library

**Performance Goals**: one cell on 6 screening folds ≤ 30 min at default size; baselines ≤ 5 min (SC-001); first
matrix ≥ 40 cells ≤ 48 h (SC-005)

**Constraints**: one heavy job at a time (busy check shared with 057 / run_folds); memory pre-flight refusal; no
writes to `saved_data/models` or shared `/tmp` checkpoint stems; no f15+ data; deterministic per seed; no pair- or
strategy-specific code in the core

**Scale/Scope**: 10 pairs × ~200k bars; ~290k training windows per fold; windows 16–256 bars; inputs 8–58 columns;
~6 architectures × 2–3 sizes × ~8 labels × 3–4 input settings (matrix declared, not exhaustive)

## Constitution Check

*GATE: checked before Phase 0 and again after Phase 1.*

| Principle | Status | How |
|---|---|---|
| I / II (deployment regime; distant eras) | PASS | early f02–f07 and late f08–f14 both required; f15+ never used |
| III (learnability is not edge) | PASS | the harness only promotes cells to backtested arms (FR-020); acceptance stays P&L |
| IV (parameters live) | PASS | reproduction gate (production weights' inference parity + retrain parity); replay check per cell; recipe recorded per cell and its effect measured |
| V (realistic execution) | N/A | no trades simulated; top-decile net uses the 057 cost assumption, descriptive |
| VI (diagnose before tuning) | PASS | recipe diagnosis writes per-class / per-epoch diagnostics before any variant (FR-012) |
| VII (validate cheaply) | PASS | the feature IS the cheap gate before backtests; synthetic tests before MLX runs |
| VIII (one space at a time) | PASS | recipe variants one space at a time, declared up front (FR-013) |
| IX (orthogonality) | N/A | |
| X (structural, not per-pair) | PASS | pair-agnostic core; per-pair results reported only |
| XI (no leakage, 1.2.0) | PASS | harness mode fits scalers per fold on training rows, purges label horizon from training and validation; production mode (gate only) reuses the global scaler, as 057 permits and records |
| Repo constraints | PASS | code under `user_data/strategies/research/flh`; no strategy code in Framework; `.venv`; explicit staging; 057 core touched only to register the adapter, extend `busy.HEAVY`, and add an opt-in `default_eras` (eras by fold id) to the pre-registration lookup |

Post-design re-check (after Phase 1 and /speckit-analyze): PASS. 057-core changes: adapter registration, `busy.HEAVY`,
and `default_eras` (analyze G1: every cell has a new model id, and the pre-registration must be committed before
predict, so per-id eras would need a commit per cell). The windowed-baseline requirement is met inside the adapter's
`frame()` (research R2). XI disclosure (analyze G2): production mode reports the global `main_scaler` as a fixed input
scaler with its fit-span record; harness mode reports per-fold, non-shared scalers fitted before the test window.

## Project Structure

### Documentation (this feature)

```text
specs/058-forward-label-harness/
├── plan.md              # this file
├── research.md          # Phase 0 decisions
├── data-model.md        # Phase 1 entities
├── quickstart.md        # Phase 1 validation guide
├── contracts/
│   ├── cli.md           # commands, arguments, exit codes
│   ├── cell.md          # cell / matrix declaration schema and hashing
│   └── architecture.md  # plug-in contract for architectures, sizes, labels, input sets
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root = user_data/strategies)

```text
research/flh/
├── __init__.py
├── __main__.py          # CLI: build-cache, cell, repro, diagnose, matrix, table, promote
├── registry.py          # architectures + sizes, label registry, input-set registry (by name)
├── labels.py            # label wrappers over TrainingSignals + return-sign / regression; horizons
├── inputs.py            # input sets (aro24, raw8, raw8_xa); per-pair full-history frame build + cache
├── windows.py           # per-fold scaler fit, lazy windowing, purge, train/val/test row selection
├── recipe.py            # Recipe dataclass; production defaults; declared variants
├── train.py             # harness MLX training loop + inference; memory pre-flight; seeding
├── production.py        # production-mode retrain via the strategy's TrainingEngine (gate only)
├── cells.py             # Cell / Matrix definitions, hashing, run-dir layout, resume
├── repro.py             # reproduction gate vs the 057 cs_tba card
├── diagnose.py          # recipe diagnosis on a label (diagnostics, then variants)
├── matrix.py            # resumable runner, one cell at a time, busy check
├── readout.py           # comparison table + capacity / window readout
├── promote.py           # pre-registered promotion rule
├── preregistration.json # eras, gate tolerance, promotion rule (committed before reads)
├── matrices/            # committed matrix declarations (*.json)
├── cache/               # git-ignored frame / label caches
├── runs/                # git-ignored per-cell weights / predictions (cell.json + summary committed)
└── tests/

research/model_check/adapters/flh.py   # 057 adapter over harness runs (+ registration in adapters/__init__.py)
research/model_check/core/busy.py      # HEAVY regex gains `research\.flh (cell|repro|diagnose|matrix)`
research/model_check/core/folds.py     # eras lookup falls back to prereg["default_eras"] (by fold id) when present
docs/FLH.md                            # user documentation (incl. plugging in an architecture)
```

**Structure Decision**: a new research package beside `research/model_check`, depending on it (scoring) and on the
Framework / NNNC classifier code (architectures, label functions, production training), never the other way round.

## Phases (delivery order)

1. **Foundations** — registry, labels (+ look-ahead self-test), input-set frame cache, windows / purge, cell hashing.
2. **US1 one cell** — harness training loop, inference, `flh` adapter, card for one cell; timing recorded.
3. **US2 gate** — production-mode retrain of cs_tba (f02–f14), inference parity on production weights (exact), retrain
   parity vs the 057 card (±0.01 AUC per era); matrix refuses until PASS.
4. **US3 recipe** — diagnosis on multi-horizon vote, variants one space at a time, adopt recipe.
5. **US4 matrix** — runner, resume, comparison table, capacity / window readout.
6. **US5 promotion** — rule committed before the first matrix read; promotion list; confirm on all folds.
7. **US6 plug-in + docs** — `docs/FLH.md`, worked example architecture.

Heavy steps (gate retrain, diagnosis, matrix) start only after the running 057 queue finishes (one heavy job).

## Complexity Tracking

| Item | Why needed | Simpler alternative rejected because |
|---|---|---|
| Two training modes | the gate must reproduce production; the matrix must be leak-clean and tunable | one mode either cannot reproduce the 057 card or inherits production's global scaler / unpurged labels / fixed recipe |
| Windowed summary columns for baselines | fair same-window baselines (FR-009) | one-row baselines flatter deep / long-window models; full flattening is 6k columns |
