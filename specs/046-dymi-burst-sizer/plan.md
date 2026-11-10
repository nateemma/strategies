# Implementation Plan: dymi_period burst sizer on the gbb width book

**Branch**: `046-dymi-burst-sizer` (spec dir; commits to master) | **Date**: 2026-11-09 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/046-dymi-burst-sizer/spec.md`

## Summary

Size the model-free width book (w_free) by the volatility burst 045 found: stake × m_hi when
`dymi_period < 14` on the signal bar, × m_lo otherwise. The ratio is 2 and the sizer is capital-neutral at
the burst share of all earlier trades (expanding). It is judged against the recorded w_free run on the 15 walk-forward folds
with the harness's sizer judgement (`judge_one`, as for cs_aro / cs_free) plus paired IMPROVED. Beside it
run a neutral arm, a placebo arm, the 2022 era on the Y22 book, and an exploratory burst × cs_free arm.

The implementation is:
- one strategy-side mixin (`NNNC/_burst_sizer.py`) on the existing `WidthSizerMixin` tag/stake path;
- generated arm classes;
- a study package `research/burst_sizer/` that builds the classes and plans, checks the instrument and
  judges.

Decisions: [research.md](research.md).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`), freqtrade backtesting

**Primary Dependencies**:
- `NNNC/_width_book.py` (WidthBookMixin), `NNNC/_width_sizer.py` (WidthSizerMixin: tags + `stake_weight`);
- `evaluation/run_folds.py` (fold runs), `evaluation/pool.py`, `research/nnnc_switches/judge.judge_one`;
- `research/pair_triggers/judge.refusals` (the pre-registration gate);
- `research/nnmt/build_arms.key_of` (model keys);
- 045's `results/trades.feather` (offline burst flag, check iii);
- 044's E0 plan pattern (`research/width_oracle/`).

**Storage**:
- Fold records come from run_folds' standard results (`evaluation/folds/results_<tag>_seed1.json`).
- Study outputs go to `research/burst_sizer/` (prereg, instrument.json, verdict.json, report.md).

**Testing**: pytest `research/burst_sizer/tests`:
- stake-weight algebra, capital neutrality and tag parsing;
- placebo determinism;
- share computation.

**Target Platform**: macOS / Apple Silicon, local

**Project Type**: research study inside the strategies repo

**Performance Goals**: a sizer backtest reuses fold weights (≈ 3 min / 15 folds + startup). The whole study
is 15 × 3 arms + 2 + 4 × 2 fold runs, under 2 h sequential.

**Constraints**:
- one heavy job at a time; never touch pids 2661 / 41849;
- NNNC suspension: backtests wait for the 036 gate or the user's go-ahead;
- Framework untouched; no `bot_start` override (re-keying);
- model keys asserted equal to the base classes'.

**Scale/Scope**: 981 w_free trades on 15 folds; about 600 E0 trades; 10 pairs

## Constitution Check

| Principle | How this plan complies |
|---|---|
| I. Deployment regime | The verdict is on the 2023–26 walk-forward folds; halves are the persistence test |
| II. Distant era | E0 (2022) is required not negative |
| III. Learnability ≠ edge | The verdict is backtest P&L and risk only |
| IV. Liveness | Neutral arm byte-identical; burst stake > non-burst; flag = 045's offline flag; entries ≥ 98% equal |
| V. Realistic | Liquidity cap and max_stake still apply; the realised ratio and capped entries are reported; 15 bp sensitivity; freqtrade lookahead-analysis on one fold class |
| VI. Diagnose before tuning | No tuning; one ratio |
| VII. Validate cheaply | 045 was the cheap screen; this is the gated build |
| VIII. One space | One parameter (the ratio, fixed at 2) |
| IX. Orthogonality | Correlation of the burst with atr_pct_roll and with the ARO agree flag is reported |
| X. No per-pair code | One global rule |
| XI. No leakage | The flag is read on the signal bar (shifted dataframe row used by entries); the share comes from earlier trades only (expanding) |

Gate: PASS (no violations).

## Project Structure

### Documentation (this feature)

```text
specs/046-dymi-burst-sizer/
├── spec.md, plan.md, research.md, data-model.md, quickstart.md
├── contracts/cli.md
├── checklists/requirements.md
└── tasks.md
```

### Source Code

```text
NNNC/
├── _burst_sizer.py          # BurstSizerMixin: tag :burst / :calm from dymi_period; stake_weight from BURST_SHARE
├── NNNC_BS_FREE.py          # generated: burst sizer on w_free (WIDTH_CUTS = NNNC_W_FREE's)
├── NNNC_BS_FREE_NEUTRAL.py  # generated: weights (1, 1)
├── NNNC_BS_FREE_PLACEBO.py  # generated: seeded hash flag at share s
├── NNNC_BS_FREE_Y22.py      # generated: burst sizer on NNNC_W_FREE_Y22
└── NNNC_BS_CS_FREE.py       # generated: burst multiplier × cs_free's agree/disagree weight
research/burst_sizer/
├── __init__.py, common.py   # paths, folds, halves, constants, refusals
├── build.py                 # classes + plans (+ per-fold BURST_SHARES from earlier trades (expanding)), keys asserted
├── instrument.py            # checks i–iv
├── judge.py                 # verdict.json by the pre-registered rule
├── report.py                # report.md
├── preregistration.json
└── tests/
```

**Structure Decision**: The mixin lives in `NNNC/`, next to `_width_sizer.py`; it is strategy-side, not
Framework. The study package follows `research/train_window/cs_free.py`.

## Complexity Tracking

None.
