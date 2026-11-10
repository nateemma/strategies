# Implementation Plan: Blind forward check of the 046 burst sizer

**Branch**: `048-burst-sizer-forward` (spec dir; commits to master) | **Date**: 2026-11-10 | **Spec**: [spec.md](spec.md)

## Summary

The check runs four arms on 2026-09-07 → 2026-11-10, each frozen at 046 b150w's fold f14: the width book,
the burst sizer, the placebo and the neutral sizer.
- **Plans:** each is a copy of the arm's b150w plan, keeping f14 only, renamed `fwd1`, with the test range
  replaced.
- **What stays frozen:** `MODEL_TRAIN_TIMERANGE` stays f14's, which keeps the model key, the width cut and the
  burst share on f14.

A small package, `research/burst_forward/`, builds the plans, runs them (one at a time, under the same refusals
as 046), checks the instrument, and computes the pre-registered reading with a paired bootstrap. It also
computes the per-stake burst/calm mechanism table.

It reuses 046's mixin, classes, configs and instrument functions. Strategy and Framework code are untouched.
Decisions: [research.md](research.md).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)

**Primary Dependencies**: numpy, pandas, talib-free pandas formula for dymi_period; 046 `research.burst_sizer`
(common, instrument, run.busy); `evaluation.pool`; 043 `research.leak_oracle.common` (pre-registration gate)

**Storage**: plans `evaluation/folds/plan_fwd_<arm>_b150w.json`; arm records `regime/arms/fwd_*_b150w_fwd1_FWD1.json`;
outputs `research/burst_forward/{instrument,reading}.json`, `report.md`

**Testing**: pytest `research/burst_forward/tests` (reading rule, bootstrap, dymi formula vs the 037 cache in-sample)

**Performance Goals**: four arms × one 64-day fold ≈ 4 × 1 min; analysis < 1 min (SC-004 < 30 min)

**Constraints**: no training (strict eval + borrowed weights refusal); one heavy job at a time; pre-registration
committed before any forward arm runs; never touch pids 2661 / 41849; run under `zsh -ic` (JWT env)

**Scale/Scope**: ≈ 47 forward trades, ≈ 13 burst

## Constitution Check

| Principle | Compliance |
|---|---|
| I / II Deployment regime, distant era | The forward window is the newest data; the check is blind, adding to 046's eras |
| III Learnability ≠ edge | The reading is on P&L only |
| IV Liveness | Neutral ≡ width book; realised multiplier burst > calm; independent burst-flag recomputation |
| V Realistic | Same liquidity cap and fee; 15 bp sensitivity; blocked entries reported |
| VII Validate cheaply | About 5 min of runs; no build beyond plans and analysis |
| XI No leakage | Frozen f14 state (data ≤ 2026-06-14 for weights, ≤ 09-07 for every 046 decision) |
| Framework / repo | Only `research/burst_forward/`, `specs/048-*`, generated plans |

No violations.

## Project Structure

```text
research/burst_forward/
├── __init__.py
├── README.md
├── common.py            # window, arms, paths, refusals (046 busy check + prereg gate + JWT env)
├── preregistration.json
├── build.py             # forward plans from the b150w plans (f14 → fwd1), key check
├── run.py               # run_folds per arm, sequential
├── dymi.py              # independent dymi_period from close
├── instrument.py        # checks i–v → instrument.json
├── analyze.py           # reading + bootstrap + mechanism table → reading.json
├── report.py            # → report.md
└── tests/
```

## Complexity Tracking

None.
