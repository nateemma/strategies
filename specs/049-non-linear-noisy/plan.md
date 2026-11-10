# Implementation Plan: non-linear-noisy — state-space filters

**Branch**: `049-non-linear-noisy` (spec dir; commits to master) | **Date**: 2026-11-10 | **Spec**: [spec.md](spec.md)
**Literature**: [literature.md](literature.md) | **Decisions**: [research.md](research.md)

## Summary

- **Library:** `utils/StateFilters.py` (built). Causal, rolling state-space filters: Kalman level / trend /
  accel (+ robust, + adaptive), IMM (trend / chop / turbulent), BOCPD, Hamilton Markov-switching variance,
  time-varying beta to BTC, and a 2-regime particle filter. Each is a numba forward recursion with carried
  state, so chunked == batch and a one-candle update is O(1).
- **Package:** `research/nonlinear_noisy/` adds:
  - per-pair parameter fits on 2021 (before every scored window);
  - a plot-only freqtrade strategy (`StateFilters/SF_FilterPlot.py`) and a frontier page;
  - four pre-registered offline screens:
    - (a) whipsaw frontier at matched lag;
    - (b) filter-projected crossings on 047's rows;
    - (c) present-state filter quantities as width-book trade splits (047's rule), against volatility baselines;
    - (d) market-level bear gates (045 stage-3 rule) against realised-volatility and drawdown gates.
- **No change** to Framework/ or any strategy; no backtest.

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)
**Primary Dependencies**: numpy, pandas, numba, scipy.optimize, plotly (frontier page); freqtrade (plot only);
045 `research.indicator_voi` (trades, stats, Rows), 047 `research.crossing_voi` (events, stats, stage-1 score,
stage-0 BA, break-even), 043 `research.leak_oracle.common` (pre-registration gate)
**Storage**: outputs under `research/nonlinear_noisy/results/` (JSON + small feather; large intermediates gitignored)
**Testing**: pytest `research/nonlinear_noisy/tests` (library equivalence/causality done: 23 tests) + screen rules
**Performance Goals**: all filters × 11 pairs full history < 5 min (measured: ~7 s per pair for all filters);
fits < 20 min; screens (a)–(d) < 2 h total
**Constraints**: one heavy job at a time (refuse while a freqtrade backtest runs); pre-registration before any
screen statistic; filters causal (no smoother); parameters from data before every scored window
**Scale/Scope**: 10 pairs + BTC, ~200k bars each; 1583 trades; 047's 162 eligible rows; ~14 quantities, ~7 gates

## Constitution Check

| Principle | Compliance |
|---|---|
| I/II Deployment regime, distant era | Late and E0 (2022) are confirm eras for (c); (d) requires every era; (a) per era |
| III Learnability ≠ edge | (a)/(b) BA and whipsaw rates are descriptive unless they move P&L; (c)/(d) decide on P&L splits |
| IV Liveness | Library equivalence/causality tests; positive (own fwd-return) and random controls; baselines scored identically |
| V Realistic | net5 / net15 as 045; offline splits ignore re-sequencing (stated; 046 wallet-ceiling precedent) |
| VI Diagnose first | The plot tool precedes any statistic |
| VII Validate cheaply | All offline; candidates only become backtest specs |
| IX Orthogonality | Every quantity reports Spearman with atr_pct_roll and the dymi burst; the literature's main warning (regime ≈ volatility state) is tested by baselines |
| XI No leakage | Fits on 2021 only (all scored windows ≥ 2022-01-01); filters forward-only; warm-up excluded |
| Framework / repo | Only `utils/StateFilters.py` (new), `StateFilters/` (plot strategy), `research/nonlinear_noisy/`, `specs/049-*` |

No violations.

## Project Structure

```text
utils/StateFilters.py                    # library (done)
StateFilters/SF_FilterPlot.py            # plot-only freqtrade strategy (scripts/plot_strat.sh StateFilters SF_FilterPlot)
research/nonlinear_noisy/
├── common.py           # paths, eras, constants, gates (prereg + busy)
├── params.py           # 2021 per-pair fits -> results/params.json (+ defaults, fallbacks)
├── series.py           # run every filter per pair with fitted params -> results/filters/<pair>.feather (gitignored)
├── frontier.py         # screen (a) + frontier.html
├── projection.py       # screen (b)
├── quantities.py       # screen (c)
├── gates.py            # screen (d)
├── verdict.py, report.py
├── preregistration.json
├── results/
└── tests/
```

## Complexity Tracking

None.
