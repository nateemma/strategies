# Implementation Plan: Indicator value-of-information screen on the gbb width book

**Branch**: `045-indicator-voi-screen` (spec dir; commits to master) | **Date**: 2026-11-09 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/045-indicator-voi-screen/spec.md`

## Summary

Rank every causal 037 indicator column by the value of knowing whether it will be higher or lower 24 bars
after a width-book signal, using the width book's own 1583 trades (044 off arm), with a per-column
circular-shift null; then rank all columns by how well persistence forecasts that bit; then, for the
columns that matter, test whether other indicators (challenger I) or the new-information inputs
(challenger N) forecast it beyond persistence, and whether splitting trades by a causal forecast keeps
the value. Entirely offline: one new package `research/indicator_voi/` reading the 037 harvest cache and
044's recorded trades and census sink. No backtest, no NN training, no strategy or Framework change.
Decisions: [research.md](research.md).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)

**Primary Dependencies**: numpy, pandas, scikit-learn (LogisticRegression, HistGradientBoostingClassifier),
scipy (Spearman); 037 `research.indicator_screen.harvest/panel` (cache reader), 044
`research.width_oracle.cells/census` (trades, sink), 043 `research.leak_oracle.common` (pre-registration gate, write_json)

**Storage**: inputs `user_data/data/indicator_screen/*.feather` (037 cache), `regime/arms/wx_off*` records
and `user_data/data/leak_oracle/` sinks (044). Outputs JSON + feather under `research/indicator_voi/results/`
(committed; feather matrices ≤ a few MB)

**Testing**: pytest `research/indicator_voi/tests` (synthetic fixtures), plus the four live instrument checks

**Target Platform**: macOS / Apple Silicon, local

**Project Type**: research study inside the strategies repo

**Performance Goals**: stage 1 (≈ 640 columns × 1000 shifts, vectorised) < 5 min; persistence for all
columns × 19 windows < 30 min; challengers for ≤ 40 columns × 19 windows ≈ 80 min (HGB ≈ 5 s/fit on 80k rows)

**Constraints**: one heavy job at a time; never touch pids 2661 / 41849; pre-registration committed before
stage 1 reads P&L; 043/044 results untouched

**Scale/Scope**: 1583 trades (E0 602, early 503, late 478), 10 pairs, 643 value columns (≈ 637 after the
calendar exclusion), 232k tradeable gbb-candidate training bars

## Constitution Check

| Principle | How this plan complies |
|---|---|
| I. Deployment regime | Late is a confirm era in every stage; full-history pooled numbers are never the headline |
| II. Distant era (NON-NEGOTIABLE) | E0 (2022) is a confirm era in stage 1 and a required era in stage 3; its model-side descriptive status (Y22 exits) is stated |
| III. Learnability ≠ edge | Stage 1 ranks by P&L value, not by predictability; the persistence ranking is explicitly descriptive; a CANDIDATE still needs a backtest |
| IV. Liveness | Four instrument checks (cache ≡ 044 census bit; 044 split reproduced; positive control passes; placebo fails) gate reading any column |
| V. Realistic | net5 = recorded profit (fee charged, liquidity-capped backtest) − 5 bp/side; 15 bp sensitivity. Offline splits ignore re-sequencing — stated |
| VI. Diagnose before tuning | No tuning; fixed model hyper-parameters in the pre-registration |
| VII. Validate cheaply | The whole study is the cheap gate before any oracle backtest |
| VIII. One space at a time | No search |
| IX. Orthogonality | Survivors are grouped by correlation (> 0.95) so duplicates are not counted as independent evidence |
| X. No per-pair code | Pooled thresholds; uniform rules across pairs |
| XI. No leakage | Forecasters train on bars with t + 24 < test_start (purge = horizon), refit per window, scaling fitted on training rows only; the shift null and placebo check the pipeline |
| Repo boundary / Framework | Only `research/indicator_voi/` and `specs/045-*` change |

Re-check after Phase 1: unchanged; no violations.

## Project Structure

### Documentation (this feature)

```text
specs/045-indicator-voi-screen/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/cli.md
├── checklists/requirements.md
└── tasks.md
```

### Source Code

```text
research/indicator_voi/
├── __init__.py
├── README.md
├── common.py          # paths, eras, constants, pre-registration gate (via leak_oracle.common)
├── preregistration.json
├── stats.py           # pure rule functions (threshold, direction, gain, shift null, BA)
├── trades.py          # 044 off trades → net5/net15, signal bar, era order
├── extract.py         # per column: change at each trade, eligibility → results/deltas.feather, columns.json
├── instrument.py      # checks (a) cache ≡ census bit, (b) 044 split reproduced → instrument.json
├── stage1.py          # value of information + shift null + diagnostics + checks (c)(d) → stage1.json
├── stage2.py          # persistence (all), challengers I/N (selected) → stage2.json, forecasts.feather
├── stage3.py          # forecast-split value → stage3.json
├── verdict.py         # → verdict.json
├── report.py          # → report.md
├── results/
└── tests/
```

**Structure Decision**: one study package, mirroring `research/width_oracle/`; it reuses the 037 cache
reader and 044 trade loader by import (no copies).

## Complexity Tracking

None.
