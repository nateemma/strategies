# NNNC first uses: rate cap and GARCH

Registered in [nnnc_first_uses.json](nnnc_first_uses.json) before running. Screens are not verdicts. All gains are pp against the control, early (f00-f07) / late (f08-f14). Line numbers are in [screening_log.jsonl](screening_log.jsonl).

**Result: nothing passes, and nothing is sent to confirmation.**

## Rate cap on NNNC

| Arm | Seed 1 | Seed 2 | Outcome |
|---|---|---|---|
| `rate_cap` on `wf_aro_g24` (line 12) | -9.24 / +1.04 | -6.57 / -4.68 | FAIL |
| `rate_cap_agree` on `cs_aro` (line 13) | -3.60 / +0.20 | -3.60 / -0.70 | FAIL |

**Freqtrade arm `wf_aro_rc`, seed 1:** 41.7 pp vs control 50.0, FAIL on rule (-9.29 / +1.04). This closes the gap in the cap's rating: until now it came from NNMT only.

| Check against the screen | Result | Frozen tolerance |
|---|---|---|
| Trade match | 99.9% | at least 98% |
| Largest fold wallet difference | 0.07 pp | 0.5 pp |
| Early gain, screen vs freqtrade | -9.24 vs -9.29 | within 2.32 |
| Late gain, screen vs freqtrade | +1.04 vs +1.04 | within 1.00 |

**Descriptive 2022 (`y22aro_rc`, seed 1, model trained on 2023-26):** -18.0 pp vs control -7.6. On NNMT the cap gained +24.1 on seed 1. Trades fall from 361 to 206, but f01 (-5.0 to -11.9) and f03 (-2.0 to -4.6) lose more; the cause was not diagnosed.

## GARCH on cs_aro

Correlation first ([garch_corr.json](garch_corr.json), per-pair ranks, median over folds, all bars):

| Feature | atr_pct_roll | bb_width | volreg |
|---|---|---|---|
| `vol_ratio` | 0.69 | 0.68 | 0.53 |
| `shock` | 0.00 | 0.01 | 0.00 |
| `asym` | -0.04 | -0.02 | -0.01 |

GJR asymmetry is small: median gamma 0.015. Persistence: median 0.996, and 22 of 147 fits at or above 1.

**Forecast test** ([garch_forecast.json](garch_forecast.json), rank correlation with realised variance, mean over 15 folds):

| Horizon | All bars: GARCH / ATR / rolling | Entry rows: GARCH / ATR / rolling |
|---|---|---|
| 1 h | 0.62 / 0.41 / 0.59 | 0.49 / 0.34 / 0.49 |
| 6 h | 0.73 / 0.49 / 0.73 | 0.57 / 0.45 / 0.61 |
| 24 h | 0.75 / 0.50 / 0.76 | 0.51 / 0.45 / 0.60 |

GARCH forecasts realised volatility better than `atr_pct_roll` on every fold at every horizon on all bars (QLIKE), but only about level with a 24 h rolling measure: slightly ahead on all bars' QLIKE, and behind on entry-row ranks at 6 h and 24 h. The mean QLIKE gap to ATR (2.8 to 5.3) is mostly a few near-zero ATR bars: the median gap was about 0.5-0.6 on the two folds checked (f03, f12), so use the ranks.

**Gates, seed 1 / seed 2.** Entries are model-free, so the seeds differ only through the sizer: they are not independent evidence for a gate. Round 2 was chosen after round 1 was seen.

| Rule | Round 1 cuts (all bars) | Round 2 cuts (book's tail entries) |
|---|---|---|
| `shock` low | -11.73 / -11.10, -11.69 / -9.64 | -11.24 / -11.43, -11.51 / -10.21 |
| `shock` high | -0.46 / -2.57, -0.19 / -2.16 | -0.72 / -2.49, -0.39 / -2.25 |
| `vol_ratio` high | removes 86% of signals | -18.39 / -13.62, -17.10 / -12.24 |
| `vol_ratio` low | INERT, 2 signals | -0.77 / -12.59, -0.65 / -12.60 |
| `asym` high | -19.69 / -19.99, -19.12 / -18.60 | -12.80 / -13.95, -12.35 / -13.80 |
| `asym` low | -5.54 / +1.43, -6.05 / +2.12 | -8.49 / +0.77, -7.97 / +1.12 |
| `persistence` high | -25.51 / -15.47, -23.89 / -16.04 | n/a |
| `persistence` low | -13.99 / -3.73, -14.00 / -2.28 | n/a |

**Sizer and exits**, all FAIL:

| Rule | Seed 1 | Seed 2 | ATR bar, seed 1 / seed 2 |
|---|---|---|---|
| `vol_sizer` garch | -3.64 / -6.90 | -4.31 / -6.68 | -2.80 / -4.29, -1.64 / -5.47 |
| `garch_exit` stop only | -0.02 / +0.12 | -0.02 / +0.12 | control |
| `garch_exit` k 2.897 | +0.28 / -4.22 | +0.27 / -4.60 | -4.43 / +2.46, -4.25 / +1.90 |

The stop-only arm barely moves because the stop is clamped to 4-6% and holds off for the 24 h grace.

## What this does and does not say

- No tail of these features was found where the width book's entries lose: every veto gave up gain in at least one half. Vetoing large falling bars (`shock` low) costs about 22 pp, and sizing against volatility loses too. A better forecast did not become a better book here.
- These are gates, one sizer shape and one exit swap at fixed values; they do not rule out other uses of a volatility forecast.
- `persistence` here is one value per pair and fold, so these rows do not test whether stability changes over time. See the open item.

## Open: a test of stability over time

GARCH(1,1)'s variance recursion has one pole, at `alpha + gamma / 2 + beta`; stable means inside the unit circle. A fit over years gives one fixed pole, so it cannot flag a period turning unstable. That needs a pole estimated per bar on a rolling window. Not run; the user's call.
