# Implementation Plan: Forward-label discovery and value screen

**Branch**: `develop` (nested strategies repo; no feature branch) | **Date**: 2026-11-20 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/059-label-discovery/spec.md`

## Summary

A CPU-only package `research/fld` that, for any registered input set, (1) builds leak-checked statistics of the
future path, (2) proposes predictable future combinations by regularised CCA, raw and with forward volatility
partialled out, (3) screens a pre-registered label grid plus the proposed labels for ACHIEVABLE skill (linear + the
057 tree, purged walk-forward, early era for selection, late era blind) and REQUIRED skill (an AUC-matched degraded
oracle valued offline as entries or as a width-book filter), and (4) issues a pre-registered feasibility verdict per
label × input set under Holm control. The study runs it over 13 input sets (all price input families used so far
plus 051 non-price and 053 depth) and writes a ranked map and a summary naming the next lever. Design decisions:
[research.md](research.md).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)

**Primary Dependencies**: numpy, pandas, scikit-learn (HistGradientBoosting, LogisticRegression, Ridge,
RobustScaler, PCA), scipy (stats.norm); reused in-repo modules: `research/flh/inputs.py` (Provider, input cache,
causal_check), `research/flh/cells.fold_plan`, `research/model_check/core/stats.py`, `research/burst_sizer/instrument`
(w_free trades), 045 / 049 / 050 / 051 / 053 builders. No MLX, no freqtrade backtest.

**Storage**: parquet / json under `research/fld/cache/` (uncommitted) and `research/fld/results/` (committed
summaries only).

**Testing**: pytest under `research/fld/tests/` (synthetic paths for leak checks, CCA controls, oracle calibration,
verdict rule).

**Target Platform**: macOS Apple Silicon, 64 GB, sharing the machine with a GPU trainer.

**Project Type**: research library + CLI (`python -m research.fld ...`).

**Performance Goals**: SC-001 aro24 proposal ≤ 2 h CPU; full study ≤ 3 days CPU (≈ 10k tree/linear fits).

**Constraints**: CPU-only, 2 threads, `nice`; free-memory floor 8 GB; must not slow the GPU job by > 10% (SC-006);
leak-free (Constitution XI): per-fold scalers / PCA / CCA fitted on training rows only, purge ≥ label horizon.

**Scale/Scope**: 10 pairs × ~190k 15-minute bars; 13 input sets; 60 grid labels + ≤ 4 proposed per set (≈ 830
cells); 6 screen folds.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How this plan complies |
|---|---|
| I. Deployment regime | late era (f08–f14, 2025–26) is the confirmation era and is reported first in the summary |
| II. Distant eras (NON-NEGOTIABLE) | feasible requires the early era (2023–24) AND the late era; 6 folds across both |
| III. Learnability is not edge | the verdict needs required (break-even) skill met, not just skill; nothing adopted; candidates still need arms |
| IV. Live parameters | each label's oracle at perfect knowledge must differ from the random placebo (liveness); controls run first |
| V. Lookahead-clean ≠ realistic | costs (10 bp) in every valuation; the screen is labelled a screen; realistic execution is the arm's job |
| VI. Diagnose before tuning | no tuning: learners and λ fixed in the pre-registration; controls and per-fold diagnostics reported |
| VII. Validate cheaply | the whole feature is the cheap gate before 058 cells / arms |
| VIII. One space at a time | no hyperparameter search |
| IX. Orthogonality | volatility-partialled proposal; paired difference vs price-only on shared bars |
| X. Structural, not per-pair | no pair-specific code; pairs come from the config whitelist |
| XI. No leakage | future statistics perturbation-checked; inputs causality-checked; per-fold fits; purge ≥ h; daily data lagged |
| Repo constraints | code under `user_data/strategies/research/fld`; nothing in Framework; explicit staging |
| Workflow gates | pinned folds/eras; negative result recorded with equal weight |

Result: PASS, no violations (re-checked after Phase 1: PASS).

## Project Structure

### Documentation (this feature)

```text
specs/059-label-discovery/
├── plan.md              # this file
├── research.md          # R1–R9 decisions
├── data-model.md        # entities and file formats
├── quickstart.md        # validation run
├── contracts/cli.md     # command-line contract
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root = user_data/strategies)

```text
research/fld/
├── __init__.py
├── __main__.py          # CLI (contracts/cli.md)
├── registry.py          # input-set and label-family registries (strategy-agnostic)
├── future.py            # future-path statistics + perturbation check
├── inputs.py            # input-set builders (flh Provider, 035 cache, 045/049/050/051/053), trailing summaries,
│                        # coverage, causality
├── propose.py           # regularised CCA, volatility partialling, controls, fold alignment
├── labels.py            # grid + proposed-label construction
├── skill.py             # linear + tree per cell per fold, era tables
├── oracle.py            # AUC-matched degraded oracle, entry and width-book valuation, break-even
├── verdict.py           # Holm, feasibility rule, map, summary
├── runner.py            # resumable cell runner, cache keys, light-mode guards
├── preregistration.json # committed before any result
├── README.md            # reuse guide (FR-023)
├── cache/               # uncommitted
├── results/             # committed summaries
└── tests/
```

**Structure Decision**: a single research package beside `research/flh`, reusing its input cache and the 057 stats;
no Framework or strategy code changes.

## Phases

- **Phase 0** (done): [research.md](research.md).
- **Phase 1** (done): [data-model.md](data-model.md), [contracts/cli.md](contracts/cli.md),
  [quickstart.md](quickstart.md).
- **Execution order once implemented**: tests → pre-registration commit → future statistics + leak checks → controls
  (CCA positive / null, oracle calibration) → aro24 proposal (SC-001) → all-sets proposal → early-era skill + oracle
  → early verdict commit → late-era confirmation → map and summary.

## Complexity Tracking

None: no constitution violations.
