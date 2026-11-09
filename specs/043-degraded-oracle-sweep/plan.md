# Implementation Plan: Degraded-Oracle Sweep

**Branch**: `043-degraded-oracle-sweep` (spec dir; commits to master) | **Date**: 2026-11-08 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/043-degraded-oracle-sweep/spec.md`

## Summary

Measure how much skill a forecaster would need to replace Ichimoku's leaked Chikou confirmation
(`close[t+26] > close[t]`), and whether anything causal reaches it. A generic `LeakOracleMixin`
(`utils/LeakOracle.py`) ANDs a registered leaked bit, perfect or degraded by flip or magnitude-aware
noise, onto a strategy's final entry candidates. The noise is a deterministic per-bar hash. Generated
arm classes run through the existing walk-forward harness (15 folds plus a 2022 distant era E0),
one at a time. Offline predictors (logistic on a truncation-tested causal feature set, and 038's AR/Holt at
N=26) are scored in the same unit, balanced accuracy on candidate bars. A rule committed before the
sweep turns break-even against achievable skill into BUILD / DON'T BUILD / INCONCLUSIVE. A replay arm (logistic's own out-of-sample bits) checks the BA-to-P&L mapping on a real predictor. Details:
[research.md](research.md).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)

**Primary Dependencies**: freqtrade (upstream, untouched), pandas, numpy, scikit-learn (logistic),
statsmodels via `utils/Forecasters.py` (038 AR/Holt), finta (Ichimoku lines), TA-Lib

**Storage**: feather sinks and census under `user_data/data/leak_oracle/` (not committed). JSON
results, calibration and preregistration under `research/leak_oracle/` (committed). Generated arm
classes in `SimpleStrategies/Ichimoku_LO_*.py` (gitignored)

**Testing**: pytest (`utils/tests`, `research/leak_oracle/tests`, `evaluation/tests`), plus freqtrade
runs for byte identity, refusal and lookahead-analysis

**Target Platform**: macOS / Apple Silicon, local

**Project Type**: research instrument plus study inside the strategies repo

**Performance Goals**: ≈ 4 min per arm (15 folds + E0), 68 arms (67 + the replay arm) ≈ 4.5 h sequential. Offline
predictors take under 10 min.

**Constraints**: one heavy job at a time; never touch the live dry-run pids (2661, 41849); oracle off
must be byte-identical; no Framework/ edits

**Scale/Scope**: 10 pairs × 15m, 2021-03 → 2026-09; ~2,200 baseline trades over the fold span

## Constitution Check

*GATE: checked before Phase 0 and re-checked after Phase 1.*

| Principle | How this plan complies |
|---|---|
| I. Deployment regime | Verdict needs late as well as early and E0; full-history is never the headline |
| II. Distant era (NON-NEGOTIABLE) | E0 = 2022 is a true distant era (model-free strategy, no training window), plus the early/late halves |
| III. Learnability ≠ edge | Break-even is measured in backtest P&L after costs. BA only maps predictors onto that P&L curve, and no predictor is accepted on BA alone. BUILD only licenses a separate feature that must pass on P&L. A replay arm backtests the logistic predictor's own bits, checking the BA-to-P&L mapping on a real predictor (FR-014) |
| IV. Liveness | Perfect arm: BA = 1.0 and a trade set ≠ off. flip p=0.5: BA ≈ 0.5 and per-trade profit ≈ off. Off: byte-identical. Realised BA is measured per arm |
| V. Realistic / end-to-end lookahead | Liquidity cap active (BaseStrategy). Slippage deducted on top of fees. lookahead-analysis: off passes, perfect flagged (control) |
| VI. Diagnose before tuning | No tuning; logistic C fixed; error-shape diagnostic shows which noise model the predictors resemble |
| VII. Validate cheaply | This IS the cheap gate before any predictor build. R0 checked trade count first |
| VIII. One space at a time | No search |
| IX. Orthogonality | N/A (no new factor added to a book) |
| X. No per-pair code | Noise, σ and calibration are uniform across pairs |
| XI. No leakage in model evaluation | Logistic is standardised per fold on training only, with a purge ≥ 26 candles. Features are truncation-tested. Null control |
| Repo: Framework agnostic | Mixin in utils/; registration in the strategy file; no Framework/ edits |
| Repo: params merge | Generated arms set only `LEAK_ORACLE`; no fresh `buy_params` |
| Quality gates 1–7 | Pinned windows (copied plan), 3 eras, liquidity, liveness, 5 seeds, trade counts reported, no feature-list change (no scalers) |

**Result**: PASS. One justified exception is recorded under Complexity Tracking.

## Project Structure

### Documentation (this feature)

```text
specs/043-degraded-oracle-sweep/
├── plan.md  research.md  data-model.md  quickstart.md
├── contracts/leak_oracle_api.md
├── checklists/requirements.md
└── tasks.md            # /speckit-tasks
```

### Source Code (`user_data/strategies/`)

```text
utils/LeakOracle.py                      # mixin, registry, noise, sink (generic)
utils/tests/test_leak_oracle.py
SimpleStrategies/Ichimoku_LO.py          # registers "ichimoku_chikou"; Ichimoku_LO(LeakOracleMixin, Ichimoku), off
SimpleStrategies/Ichimoku_LO_perfect.py  # committed: census + control arm
SimpleStrategies/Ehlers_Ichimoku_LO.py   # Story 5 reuse
SimpleStrategies/Ichimoku_LO_*.py        # GENERATED sweep arms (gitignored)
evaluation/run_folds.py                  # narrow preflight branch for LEAK_SIGNAL classes
evaluation/tests/test_run_folds_leak_oracle.py
research/leak_oracle/
├── README.md  preregistration.json  calibration.json  causality.json
├── generate.py  calibrate.py  sweep.py  bytecheck.py
├── cells.py  features.py  predictors.py  verdict.py  report.py  common.py
├── plans/                               # generated plans (committed: they pin the windows)
├── results/                             # cells.json achievable.json verdict.json
└── tests/
```

**Structure Decision**: The instrument goes in `utils/`, beside `LabelOracle.py`. The study code goes in
`research/leak_oracle/`, as 038/042 did. Strategy registration goes in `SimpleStrategies/`, and the
harness change is one branch in `evaluation/run_folds.py`.

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|---|---|---|
| Deliberately non-causal arms pass the no-model causality preflight (Constitution V's intent) | The oracle IS a lookahead, by declaration. It is the instrument being measured | Bypassing the preflight silently would hide it. Registering a fake PASS in the trigger causality file would corrupt that file. Instead the branch admits only `LEAK_SIGNAL` classes, prints a declaration, stamps the record, and those classes refuse to run outside backtest |
