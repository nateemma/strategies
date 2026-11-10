# 049 non-linear-noisy — state-space filters on the gbb width book: report

Spec `specs/049-non-linear-noisy/`; literature `literature.md`; rule `preregistration.json` (commit `641f7f95`), committed before any screen statistic. **A screen**: offline, nothing adopted.

## SUMMARY

**Verdict: NO_CANDIDATE**

- **Claim 1 (Kalman-filtered EMAs give far fewer false crossovers)**: does NOT hold — families passing at matched lag: none. Also: the 2021 MLE of the local-trend model puts the measurement noise at ~0 on every pair, so the likelihood-optimal Kalman filter at 15 m is the identity; smoothing is a tuning choice exactly like an EMA span.
- **Claim 2 (filter velocity anticipates crossings)**: does NOT hold — share of 047 rows where the projection beats 047's mechanical forecaster: {'E0': 0.0723, 'early': 0.0904, 'late': 0.1024}; survivor BA {'E0': 0.5324, 'early': 0.5216, 'late': 0.5191} vs break-even 0.666, split pass False.
- **Claim 3 (slope with certainty as a long-only regime filter)**: does NOT hold — gate candidates none.
- **Present-state quantities (sizer leads)**: none pass; baselines passing: [].

## Library and parameters

`utils/StateFilters.py`: causal rolling filters (Kalman level/trend/accel, robust, adaptive, IMM, BOCPD, Hamilton MS variance, TV beta, particle filter). All filters on all 11 pairs' full history: 96.2 s; one-candle update ~0.01 ms. 2021 fits: qualified ['SOL', 'AAVE', 'LTC', 'BCH'] (others pooled).

## (a) Whipsaw frontier (`results/frontier.html`)

| family | era | EMA lag (span 6 / 12 / 24) | EMA false rate | family false rate at that lag | relative reduction |
|---|---|---|---|---|---|
| kf_level | E0 | 0.0 / 1.0 / 3.0 | 0.526 / 0.352 / 0.221 | 0.644 / 0.448 / 0.221 | -22.6% / -27.4% / +0.0% |
| kf_level | early | 0.0 / 2.0 / 3.0 | 0.544 / 0.387 / 0.253 | 0.648 / 0.387 / 0.253 | -19.2% / +0.0% / +0.0% |
| kf_level | late | 0.0 / 1.0 / 4.0 | 0.543 / 0.376 / 0.236 | 0.640 / 0.475 / 0.212 | -17.9% / -26.2% / +10.4% |
| kf_trend | E0 | 0.0 / 1.0 / 3.0 | 0.526 / 0.352 / 0.221 | 0.654 / – / – | -24.4% / – / – |
| kf_trend | early | 0.0 / 2.0 / 3.0 | 0.544 / 0.387 / 0.253 | 0.664 / – / – | -22.1% / – / – |
| kf_trend | late | 0.0 / 1.0 / 4.0 | 0.543 / 0.376 / 0.236 | 0.661 / – / – | -21.8% / – / – |
| kf_robust | E0 | 0.0 / 1.0 / 3.0 | 0.526 / 0.352 / 0.221 | 0.651 / – / – | -23.8% / – / – |
| kf_robust | early | 0.0 / 2.0 / 3.0 | 0.544 / 0.387 / 0.253 | 0.660 / – / – | -21.4% / – / – |
| kf_robust | late | 0.0 / 1.0 / 4.0 | 0.543 / 0.376 / 0.236 | 0.655 / – / – | -20.7% / – / – |
| kf_adaptive | E0 | 0.0 / 1.0 / 3.0 | 0.526 / 0.352 / 0.221 | 0.596 / 0.389 / 0.106 | -13.3% / -10.6% / +52.1% |
| kf_adaptive | early | 0.0 / 2.0 / 3.0 | 0.544 / 0.387 / 0.253 | 0.479 / – / – | +11.9% / – / – |
| kf_adaptive | late | 0.0 / 1.0 / 4.0 | 0.543 / 0.376 / 0.236 | 0.657 / 0.219 / – | -21.1% / +41.7% / – |
| imm | E0 | 0.0 / 1.0 / 3.0 | 0.526 / 0.352 / 0.221 | 0.694 / 0.454 / – | -32.0% / -29.1% / – |
| imm | early | 0.0 / 2.0 / 3.0 | 0.544 / 0.387 / 0.253 | 0.694 / – / – | -27.5% / – / – |
| imm | late | 0.0 / 1.0 / 4.0 | 0.543 / 0.376 / 0.236 | 0.684 / 0.247 / – | -26.0% / +34.5% / – |
| zlema | E0 | 0.0 / 1.0 / 3.0 | 0.526 / 0.352 / 0.221 | – / – / – | – / – / – |
| zlema | early | 0.0 / 2.0 / 3.0 | 0.544 / 0.387 / 0.253 | – / – / – | – / – / – |
| zlema | late | 0.0 / 1.0 / 4.0 | 0.543 / 0.376 / 0.236 | – / – / – | – / – / – |

## (b) Projected crossings vs 047's mechanical forecaster

Rows where the Kalman projection's BA beats 047's mechanical BA: {'E0': 0.0723, 'early': 0.0904, 'late': 0.1024} (of 166). Survivor `fwr_p09|up|48`: BA {'E0': 0.5324, 'early': 0.5216, 'late': 0.5191}, split gain {'E0': -11.7432, 'early': -1.444, 'late': -1.5358} vs p95 {'E0': 8.6784, 'early': 4.3513, 'late': 6.4577}, pass False.

## (c) Present-state quantities (047 stage-1 rule)

Controls: positive fwd_ret(24) raw late +12.67 / E0 +20.38 (pass True); random pass False.

| quantity | side | raw late (p99) | raw E0 (p99) | strat late (p99) | strat E0 (p99) | ρ atr | ρ burst | within-burst late / E0 | pass |
|---|---|---|---|---|---|---|---|---|---|
| `burst` | 1 | +7.49 (+5.63) | +11.00 (+7.42) | +3.90 (+5.99) | +6.90 (+7.15) | -0.09 | +1.00 | -0.00 / -0.00 | raw |
| `kf_innov_z` | 0 | +3.65 (+3.39) | +4.36 (+5.84) | +2.17 (+3.35) | +3.24 (+4.69) | +0.18 | -0.48 | +2.01 / +1.96 | – |
| `akf_snr` | 0 | +4.12 (+4.20) | +2.74 (+6.78) | +2.37 (+3.44) | +2.94 (+4.97) | -0.72 | +0.03 | +3.63 / +2.64 | – |
| `atr_pct_roll` | 1 | +3.32 (+4.72) | +2.10 (+6.84) | +3.60 (+3.99) | +3.66 (+4.60) | +1.00 | -0.09 | +3.41 / +2.01 | – |
| `resid_z_ema16` | 0 | +2.58 (+3.87) | +2.94 (+7.34) | +1.36 (+3.77) | +0.93 (+5.78) | +0.19 | -0.34 | +1.73 / +0.11 | – |
| `imm_p_trend` | 0 | +5.36 (+3.61) | +1.01 (+6.41) | +3.66 (+3.61) | +0.45 (+5.23) | +0.26 | -0.47 | +4.27 / -1.09 | – |
| `beta_btc` | 1 | +3.52 (+4.74) | +0.21 (+6.99) | +3.14 (+4.96) | +1.99 (+5.39) | +0.28 | -0.08 | +5.79 / +0.18 | – |
| `imm_p_turbulent` | 1 | +5.34 (+3.57) | +0.51 (+6.31) | +3.72 (+3.61) | +0.13 (+5.23) | -0.26 | +0.47 | +4.28 / -1.67 | – |
| `ms_p_high_var` | 1 | +3.25 (+4.24) | +0.06 (+5.19) | +1.98 (+4.01) | +1.25 (+4.09) | +0.23 | +0.41 | +2.16 / -2.20 | – |
| `kf_nis_ema16` | 1 | +4.72 (+3.87) | +0.20 (+5.02) | +2.85 (+3.20) | -0.04 (+4.65) | +0.18 | +0.29 | +3.38 / -1.78 | – |
| `pf_p_turbulent` | 1 | +3.52 (+3.87) | -0.26 (+5.77) | +2.05 (+3.87) | +0.09 (+4.51) | +0.26 | +0.28 | +2.53 / -2.73 | – |
| `btc_ms_p_high_var` | 1 | +2.86 (+4.77) | +0.76 (+8.06) | +1.06 (+3.71) | -0.28 (+5.17) | -0.03 | +0.27 | +1.90 / -0.24 | – |
| `kf_accel_z` | 1 | -1.60 (+4.10) | -2.22 (+5.94) | -1.27 (+3.28) | -0.81 (+5.48) | +0.41 | -0.09 | -1.74 / -2.23 | – |
| `bocpd_p_short` | 1 | +1.30 (+4.23) | -4.54 (+6.84) | +0.65 (+3.65) | -1.88 (+5.77) | -0.57 | +0.27 | +0.81 / -6.35 | – |
| `kf_velocity_z` | 1 | -3.28 (+4.73) | -4.28 (+6.81) | -3.13 (+3.83) | -3.30 (+5.31) | +0.21 | -0.07 | -3.19 / -4.20 | – |
| `btc_kf_velocity_z` | 1 | -4.03 (+4.63) | -1.68 (+7.16) | -3.23 (+3.54) | +1.89 (+4.80) | +0.18 | -0.03 | -4.03 / -1.68 | – |
| `bocpd_log_erl` | 0 | +0.58 (+4.21) | -7.05 (+6.11) | -2.30 (+3.65) | -3.39 (+4.44) | +0.44 | -0.29 | -0.04 / -9.25 | – |

## (d) Bear gates (045 stage-3 rule, side ON)

| gate | kept E0 / early / late | gain E0 / early / late | p95 E0 / early / late | E0 loss avoided | 2023–26 forgone | pass | candidate |
|---|---|---|---|---|---|---|---|
| `G1_btc_vel_pos` | 0.18 / 0.23 / 0.24 | -0.56 / -0.63 / -4.12 | +8.96 / +3.27 / +5.27 | 1431.25 | 4549.55 | – | – |
| `G2_btc_vel_gt_m1` | 0.26 / 0.33 / 0.31 | +4.34 / -0.46 / -3.00 | +7.63 / +2.46 / +4.44 | 2031.97 | 4050.09 | – | – |
| `G3_breadth_vel_pos` | 0.18 / 0.21 / 0.22 | +8.29 / -1.75 / -4.25 | +10.26 / +3.85 / +5.12 | 2392.67 | 4766.95 | – | – |
| `G4_btc_ms_calm` | 0.47 / 0.62 / 0.73 | -0.92 / -2.86 / -2.73 | +5.42 / +1.47 / +1.70 | 701.68 | 3694.92 | – | – |
| `G5_btc_imm_not_turb` | 0.31 / 0.49 / 0.56 | -1.17 / +0.71 / -1.33 | +6.51 / +1.89 / +2.83 | 1057.02 | 2751.13 | – | – |
| `G6_own_vel_gt_m1` | 0.23 / 0.31 / 0.33 | -1.90 / +0.15 / -3.66 | +8.31 / +2.65 / +4.26 | 933.13 | 4130.55 | – | – |
| `B1_btc_atr_low` | 0.47 / 0.75 / 0.80 | -1.78 / -0.93 / -1.58 | +7.00 / +1.37 / +1.71 | 475.21 | 2212.69 | – | – |
| `B2_btc_no_drawdown` | 0.15 / 0.75 / 0.29 | -5.15 / -0.77 / -8.29 | +10.25 / +1.14 / +3.84 | 1085.57 | 3310.52 | – | – |

## Visualization

`zsh user_data/strategies/scripts/plot_strat.sh -c user_data/strategies/config/config_wf.json -n 14 StateFilters SF_FilterPlot SOL/USDT` (venv active): close, Kalman level, raw vs filtered EMA(6/48) crossings; velocity ±2σ; raw vs filtered MACD with projected crossings; IMM; surprise; BOCPD; MS / particle-filter vol regime; beta to BTC. Frontier: `results/frontier.html`.

## Caveats

- Offline splits ignore re-sequencing; E0 is descriptive for the model (Y22 exits).
- The literature review's citations are largely from recall (flagged in literature.md).
- Six pairs use pooled 2021 parameters (no 2021 data of their own).
## ERRATUM 2026-11-10: claim 1 (registered test ill-posed); exploratory κ sweep

The registered claim-1 test compared false-crossing rates at the EMA's *lag*. Lags are integer medians and
tie across spans (several spans at lag 0). The Kalman trend curves also lie at negative lags, crossing before the
centred reference. So the interpolation was degenerate: it picked the noisiest span at lag 0, or found no
overlap. The reported "18–32% more false crossings at matched lag" is that artefact, not a property of the filter.

**Corrected comparison** (exploratory, after the verdict; `results/frontier_kappa.json/.html` adds
κ = q_vel/q_level ∈ {1e-3, 1e-2, 1e-1, 1}): at EQUAL false-crossing rate, the trend filters cross EARLIER than
EMA in every era.

| family | bars earlier (span 12 / 24 / 48) |
|---|---|
| KF level | ≡ EMA (0) |
| KF trend, κ = 1e-3 | 2–3 / 6–8 / up to 17 |
| KF trend, κ = 1e-2 | 4–5 / 12–14 |
| KF trend, κ = 1e-1 | ~10 / – |
| robust trend | 1–2 / ~5 / up to 12 |
| ZLEMA | 5–6 / 9–11 |

98–99% of crossings matched a reference crossing.

**So:**
- Claim 1, read as *less lag for the same whipsaw*, HOLDS for lag-compensated smoothers.
- Plain ZLEMA does as well, so the gain comes from velocity/lag compensation, not from Kalman filtering itself.
- The filtered LEVEL still lags close like an EMA of the same span (~7–8 bars visually at turns). It is the
  fast/slow crossover that is earlier.
- Whether earlier crossovers carry P&L is UNTESTED here. 038 (Holt trend timing below costs) and 047 (crossing
  value = the trade's own return) suggest not.
- The registered verdict file is unchanged. This erratum supersedes its claim-1 line.

## Addendum 2026-11-10: do the earlier crossovers pay? No

`crossover.py`, rule `preregistration_crossover.json` (4e064334), results `results/crossover.json`, 20 s.

**S1, crossovers traded long-only** (next-bar opens, 30 bp round trip, 10 alts, 2022 → 2026-09):
- Almost every configuration loses. EMA is net positive only in the 2023–24 bull era at spans ≥ 32, where
  buy-and-hold made +1.29 (mean log return per pair).
- At equal whipsaw rate, the earlier Kalman crossovers earn LESS than the EMA. They also trade 1.7–2× as often at
  the same false rate, so they pay more costs.
- Example, span 24, net log return per pair in the early era: KF κ = 1e-3 −2.56 vs the equal-whipsaw EMA −0.35;
  κ = 1e-2 −3.51 vs −1.01.
- ZLEMA edges the equal-whipsaw EMA only at span 24 in E0 / late, both still losing (−1.70 vs −1.77;
  −3.47 vs −3.63).
- No row passes (net > 0 and > the equal-whipsaw EMA in every era).

**S2, crossover state at the width book's signal bar** (047 rule): nothing passes. The best decile-stratified
gains are about +1 against p99s of 4–13.

**S3, crossover state as a gate** (045 stage 3): nothing passes. The gates keep 20–39% of trades.

**Conclusion:** earlier crossovers are real (erratum above) but they don't pay. Crossover trading on these alts
loses to costs, and the extra responsiveness adds trades without adding edge.

