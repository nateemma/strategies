# Implementation Plan: Koopman / DMD regime and projection screen

**Branch**: `050-koopman-dmd` (spec dir; commits to master) | **Date**: 2026-11-10 | **Spec**: [spec.md](spec.md)
**Literature**: [literature.md](literature.md) | **Decisions**: [research.md](research.md)

## Summary

- **Library:** `utils/KoopmanDMD.py`, a causal online EDMD in numba. The carried state is the exponentially
  forgetting sufficient statistics A = Σ w ψ_{s+1}ψ_sᵀ and G = Σ w ψ_sψ_sᵀ. Per bar, K = A(G + ridge I)⁻¹, then the
  eigendecomposition of K. Outputs:
  - the spectral radius;
  - the dominant mode (modulus, period, damping);
  - the volatility mode (the mode loading most on squared returns: modulus, amplitude);
  - mode energy;
  - the Kᵏ projection of the return observable.
- **Baselines:** the same estimator on a returns-only time-delay dictionary (an AR(4)) is the projection baseline.
  Rolling AR(1), variance ratio, 96-bar RV, monthly GARCH(1,1) persistence, atr_pct_roll and the burst are the
  feature baselines.
- **Package:** `research/koopman_dmd/` holds:
  - the stop rule (one-step R²);
  - screens (a) projection, (b) quantities and (c) the eigenvalue gates;
  - the verdict and report;
  - the unit-circle page.
- **Plot tool:** `StateFilters/KD_KoopmanPlot.py`.
- **Reuse:** the eras, rules, controls and trades of 045 / 047 / 049. No Framework or strategy change.

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)
**Primary Dependencies**: numpy, numba (np.linalg.eig / solve supported), pandas, plotly; `arch` (GARCH baseline);
045 / 047 / 049 modules (trades, stage-1 / stage-3 scores, eras, controls, 049 gate baselines)
**Storage**: `research/koopman_dmd/results/` (JSON, html; per-pair series feather gitignored)
**Testing**: pytest `research/koopman_dmd/tests`: known-root recovery, chunked == batch, truncation, rule tests
**Performance Goals**: ~200k bars × one 10×10 eig + 48-step projection per bar, < 60 s per pair (SC-002 < 15 min total)
**Constraints**: pre-registration before any screen statistic; one heavy job at a time; causal only
**Scale/Scope**: 10 alts + BTC; 1583 trades; ~8 spectral quantities, 6 feature baselines, 6 gates

## Constitution Check

| Principle | Compliance |
|---|---|
| I / II | Late and E0 confirm eras ((b)); every era ((a), (c)) |
| III | The R² stop rule and BA are descriptive; leads are decided on P&L splits |
| IV | Recovery test on known roots; controls; baselines scored identically |
| V | net5 / net15; re-sequencing caveat |
| IX | Partial correlation with atr_pct_roll; volatility baselines incl. GARCH persistence (literature: spectra ≈ volatility clustering) |
| XI | Scales fixed from 2021; online estimator; GARCH refit monthly on the prior 30 days only |
| Framework | Only new files (`utils/KoopmanDMD.py`, `StateFilters/KD_KoopmanPlot.py`, `research/koopman_dmd/`, `specs/050-*`) |

## Project Structure

```text
utils/KoopmanDMD.py
StateFilters/KD_KoopmanPlot.py
research/koopman_dmd/
├── common.py, params.py (2021 scales), series.py (all pairs -> results/series/*.feather)
├── baselines.py (AR1, VR16, RV96, monthly GARCH persistence)
├── stoprule.py, projection.py, quantities.py, gates.py, verdict.py, report.py, unitcircle.py
├── preregistration.json
├── results/
└── tests/
```

## Complexity Tracking

None.
