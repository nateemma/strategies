# 050 Koopman / DMD on the gbb width book — report

Spec `specs/050-koopman-dmd/` (with `literature.md`); rule `preregistration.json` (commit `61d2bc60`). A screen; nothing adopted.

## SUMMARY

**Verdict: NO_CANDIDATE**. Stop rule (does the non-linear lift add return information?): **False**.

| era | R² next return: full K | AR(4) K | R² next squared return: full K | AR(1) of squares |
|---|---|---|---|---|
| E0 | -0.0821 | -0.0075 | -0.298 | -0.253 |
| early | -0.8720 | +0.0005 | -8.163 | -1.327 |
| late | -0.2319 | -0.0078 | -2.486 | -1.870 |

The 10-observable lifted operator forecasts WORSE than zero and than the returns-only AR(4) (it overfits its 10-day forgetting window). EDMD on a fixed dictionary is a ridge VAR(1); here the lift adds no information.

## (a) Projection (K^k) vs AR(4)

| k | BA full K E0 / early / late | BA AR(4) | split pass |
|---|---|---|---|
| 4 | 0.453 / 0.541 / 0.510 | 0.531 / 0.509 / 0.531 | False |
| 16 | 0.476 / 0.492 / 0.481 | 0.498 / 0.500 / 0.509 | False |
| 48 | 0.465 / 0.521 / 0.480 | 0.494 / 0.505 / 0.515 | False |

## (b) Spectral quantities vs baselines (047 stage-1)

| quantity | raw late (p99) | raw E0 (p99) | strat late (p99) | strat E0 (p99) | ρ atr | ρ RV96 | partial ρ(net, q | atr) E0/early/late | pass |
|---|---|---|---|---|---|---|---|---|
| `burst` | +7.49 (+5.63) | +11.00 (+7.35) | +3.90 (+5.27) | +6.90 (+6.76) | -0.094 | 0.08 | 0.1684 / 0.2579 / 0.1765 | raw |
| `k_vol_mode_amp` | +5.01 (+3.81) | +2.10 (+5.51) | +3.40 (+3.37) | +1.26 (+4.53) | 0.118 | 0.337 | 0.0408 / 0.1926 / 0.1443 | – |
| `atr_pct_roll` | +3.32 (+4.39) | +2.10 (+6.34) | +3.60 (+3.79) | +3.66 (+4.13) | None | 0.779 | -0.006 / -0.0008 / 0.0016 | – |
| `b_rv96` | +2.39 (+4.57) | -0.92 (+6.49) | +1.11 (+4.43) | +1.84 (+4.98) | 0.779 | None | -0.0614 / 0.1044 / 0.1028 | – |
| `b_garch_pers` | -0.91 (+3.38) | +1.04 (+4.74) | -0.93 (+3.05) | +1.40 (+4.45) | 0.075 | -0.01 | 0.0281 / 0.1079 / 0.0636 | – |
| `k_vol_mode_modulus` | +2.94 (+4.05) | -0.38 (+5.25) | +2.50 (+3.85) | -1.47 (+4.15) | 0.114 | 0.084 | -0.0053 / 0.0009 / 0.0409 | – |
| `b_ar1` | -1.37 (+4.47) | -1.55 (+4.85) | -1.96 (+3.97) | +1.15 (+4.39) | -0.124 | -0.173 | -0.0372 / 0.0338 / 0.0398 | – |
| `k_dom_energy_share` | -0.54 (+4.34) | -3.30 (+5.09) | -0.52 (+3.52) | -0.85 (+4.39) | -0.189 | -0.301 | 0.0504 / -0.0498 / 0.0521 | – |
| `b_vr16` | +1.64 (+4.10) | -4.04 (+5.64) | +0.57 (+4.04) | -3.66 (+4.69) | 0.005 | -0.259 | 0.059 / -0.0309 / -0.0826 | – |
| `k_spectral_radius` | -2.44 (+3.35) | -6.37 (+5.60) | -2.37 (+3.41) | -5.77 (+4.19) | -0.042 | -0.165 | 0.1765 / 0.0848 / 0.0681 | – |
| `k_dom_modulus` | -2.44 (+3.35) | -6.37 (+5.60) | -2.37 (+3.41) | -5.77 (+4.19) | -0.042 | -0.165 | 0.1765 / 0.0848 / 0.0681 | – |
| `k_dom_log_period` | +0.00 (+0.00) | +0.00 (+0.00) | +0.00 (+0.00) | -0.00 (-0.00) | -0.008 | -0.035 | 0.0118 / -0.1044 / 0.0207 | – |
| `k_dom_damping` | -2.44 (+3.34) | -6.37 (+5.60) | -2.37 (+3.41) | -5.77 (+4.19) | 0.042 | 0.165 | -0.1765 / -0.0848 / -0.0681 | – |

The dominant mode is almost always REAL (the persistent MA-spread observable), so `k_dom_log_period` is degenerate. The volatility-mode amplitude, the literature's priority quantity, passes late but not E0.

## (c) Eigenvalue gates (045 stage-3, side ON)

| gate | kept E0 / early / late | gain E0 / early / late | pass |
|---|---|---|---|
| `C1_own_source_rule` | 0.000 / 0.000 / 0.000 | +nan / +nan / +nan | False |
| `C2_own_radius_ge1` | 0.003 / 0.008 / 0.017 | +200.92 / -2.35 / +87.00 | False |
| `C3_own_dom_decaying` | 0.997 / 0.992 / 0.983 | -0.68 / +0.02 / -1.48 | False |
| `C1_btc_source_rule` | 0.000 / 0.000 / 0.000 | +nan / +nan / +nan | False |
| `C2_btc_radius_ge1` | 0.000 / 0.018 / 0.000 | +nan / +22.20 / +nan | False |
| `C3_btc_dom_decaying` | 1.000 / 0.982 / 1.000 | +0.00 / -0.40 / +0.00 | False |

The source's rule (dominant |λ| ≥ 1 with Im > 0) never fires on this estimator. Eigenvalues carry no direction, and conjugate pairs make the sign of Im arbitrary; the rule is ill-posed (literature).

## Not tested

- lyapunov_cbf: stability proofs / safety constraints of a known controlled system, not signals
- neural_ode: advantage is irregular sampling; 15m bars are regular
- pinn: no governing PDE for spot prices

## Tools

- Plot: `zsh user_data/strategies/scripts/plot_strat.sh -c user_data/strategies/config/config_wf.json -n 14 StateFilters KD_KoopmanPlot SOL/USDT` (venv active).
- Unit circle: `python -m research.koopman_dmd.unitcircle --pair SOL --days 14` → `results/unitcircle_SOL.html`.

Library `utils/KoopmanDMD.py`: online forgetting EDMD; all pairs in 128.9 s; one-candle ~0.1 ms.
