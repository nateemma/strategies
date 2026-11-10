# Implementation Plan: Crossing-event value-of-information screen on the gbb width book

**Branch**: `047-crossing-event-voi` (spec dir; commits to master) | **Date**: 2026-11-10 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/047-crossing-event-voi/spec.md`

## Summary

The study builds 41 crossing series from a fixed grammar:
- 40 grammar series in four families;
- the positive control, close vs the Bollinger middle band.

Most are built from 037 cache columns. The zero-lag EMA pair is computed from the cache's close.

**Events.** For every width-book trade (045's table, 1583 trades), each series gives an "up-crossing within h bars" and a "down-crossing within h bars" bit, for h ∈ {4, 16, 48, 96}.

**Stage 0** ranks every event by how well a walk-forward logistic model on present-state geometry alone predicts it.

**Stage 1** scores the perfect-knowledge split of the trades against a per-event circular-shift null:
- the raw gain;
- the gain within terciles of the trade's own h-bar forward return, so the event must add value beyond the trade's own return.

**Stage 2** tests each stage-1 survivor:
- whether a causal forecast split keeps the value: the mechanical forecaster first, then challengers I and N (gradient boosting);
- how accurate a forecast would need to be (the break-even by bit-flipping).

**Scope.** Entirely offline: one new package, `research/crossing_voi/`. It reuses 045's trade table, statistics, panel rows and model fitters by import. There is no backtest, no NN training, and no strategy or Framework change.

Decisions: [research.md](research.md).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)

**Primary Dependencies**:
- numpy, pandas, scikit-learn (LogisticRegression, HistGradientBoostingClassifier, StandardScaler);
- 037 `research.indicator_screen.harvest/panel` (cache reader, screen pairs);
- 045 `research.indicator_voi.{stats, stage2.Rows, stage2.fit_persistence, stage2.fit_hgb, stage2.side_features}`;
- 043 `research.leak_oracle.common` (pre-registration gate, write_json).

**Storage**:
- inputs: `user_data/data/indicator_screen/*.feather` (037 cache) and `research/indicator_voi/results/trades.feather` (045);
- outputs: JSON plus feather under `research/crossing_voi/results/` (committed; large intermediates gitignored).

**Testing**: pytest `research/crossing_voi/tests` (synthetic fixtures), plus the five live instrument checks.

**Target Platform**: macOS / Apple Silicon, local

**Project Type**: research study inside the strategies repo

**Performance Goals**:
- events for all pairs: under 2 min;
- stage 1 (328 rows × 1000 shifts, raw + stratified, vectorised): under 5 min;
- stage 0 (≤ 328 rows × 19 windows of logistic fits on ≤ 80k rows): about 30 min;
- stage 2 challengers (≤ 40 rows × 2 forecasters × 19 windows of HGB at ~5 s): about 2 h;
- break-even: under 5 min.
- Total under 4 h (SC-005).

**Constraints**:
- one heavy job at a time: every stage refuses while a freqtrade backtest runs (046's arms first);
- never touch pids 2661 / 41849;
- the pre-registration is committed before stage 1 reads P&L;
- 045's results stay untouched.

**Scale/Scope**:
- 1583 trades (E0 602, early 503, late 478), 10 pairs;
- 41 crossing series → 82 directed events × 4 horizons = 328 rows, including the control's 8;
- ≈ 232k tradeable gbb-candidate training bars.

## Constitution Check

| Principle | How this plan complies |
|---|---|
| I. Deployment regime | Late is a confirm era in every stage; pooled numbers are never the headline |
| II. Distant era (NON-NEGOTIABLE) | E0 (2022) is a confirm era in stage 1 and a required era in stage 2; its model-side descriptive status is stated |
| III. Learnability ≠ edge | Stage 0's predictability ranking is descriptive; acceptance is by P&L split value only; a CANDIDATE still needs a backtest |
| IV. Liveness | Five instrument checks gate reading any event result: native agreement, ZLEMA causality, the positive control passes, the random event fails, and 045's table is unchanged |
| V. Realistic | net5 = recorded profit (fee charged, liquidity-capped backtest) − 5 bp/side, with 15 bp shown. Offline splits ignore re-sequencing, stated and linked to 046's wallet-ceiling finding |
| VI. Diagnose before tuning | No tuning; fixed thresholds and model settings in the pre-registration |
| VII. Validate cheaply | The whole study is the cheap gate before any sizer or filter backtest |
| VIII. One space at a time | No search |
| IX. Orthogonality | The return-stratified gain is a pass condition, so value must be beyond the trade's own return; survivors are grouped by bit agreement over 0.95 |
| X. No per-pair code | One grammar, pooled rules, uniform across pairs |
| XI. No leakage | Forecasters train on bars whose t + h < test_start (purge = the event's own horizon) and refit per window; scaling is fitted on training rows only; ZLEMA's causality is tested by truncation |
| Repo boundary / Framework | Only `research/crossing_voi/` and `specs/047-*` change |

Re-check after Phase 1: unchanged; no violations.

## Project Structure

### Documentation (this feature)

```text
specs/047-crossing-event-voi/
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
research/crossing_voi/
├── __init__.py
├── README.md
├── common.py          # paths, eras, horizons, constants, pre-registration + busy gates
├── preregistration.json
├── grammar.py         # the fixed list of crossing series (family, a, b, aliases); ZLEMA
├── events.py          # per pair: side series, crossing bars, fires-within-h on Rows; trade bits, fwd_ret(h)
│                      #   → results/events.feather, events.json (eligibility, base rates, aliases)
├── stats.py           # stratified gain + its vectorised shift null (045 stats imported for the rest)
├── instrument.py      # checks (a) native agreement, (b) ZLEMA truncation, (e) 045 table hash → instrument.json
├── stage1.py          # value: raw + stratified gain, nulls, pass; checks (c)(d) → stage1.json
├── stage0.py          # mechanical forecaster for every eligible event → stage0.json, mech_forecasts.feather
├── stage2.py          # survivors: forecast split (mech / I / N) + break-even → stage2.json
├── verdict.py         # → verdict.json
├── report.py          # → report.md
├── results/
└── tests/
```

**Structure Decision**: one study package, mirroring `research/indicator_voi/`. It imports 045's statistics, panel rows and model fitters (no copies). Stage 0 runs after stage 1 in execution order: stage 1 is the gate, and stage 0's numbers are descriptive for all events but are needed as forecasts only for survivors. Stage 0 is numbered for the spec's logical order.

## Complexity Tracking

None.
