# 075 DVOL regime gate: report

**Verdict: NO_CANDIDATE** []

- Trades: 1583 (045 width book, as 051). B25: 314 trades, book net +328 USDT.
- Truncation test: PASS on 20 cuts.
- Instrument: ctl_fwd pass True, ctl_random pass False (needs True / False).

CANDIDATE bar on the E0 gain: +8.29 USDT/trade. Gains are USDT per trade, kept minus all, per era.

| gate | kept E0/early/late | gain E0 | gain early | gain late | p95 E0/early/late | PASS | 2022 avoided | 2023–26 forgone | B25 forgone | opposite sign E0/early/late | candidate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1_btc_atr_low | 0.47/0.75/0.80 | -1.78 | -0.93 | -1.58 | +6.89/+1.25/+1.52 | no FA | +475 | +2213 | +526 | — | no |
| B2_btc_no_drawdown | 0.15/0.75/0.29 | -5.15 | -0.77 | -8.29 | +10.63/+1.10/+3.75 | no FA | +1086 | +3311 | +1218 | — | no |
| V1_dvol_high | 0.61/0.52/0.47 | -4.05 | -0.29 | +0.46 | +5.08/+2.26/+2.48 | no FA SE | -763 | +2549 | +350 | +6.28/+0.31/-0.41 | no |
| V2_dvol_rising | 0.52/0.81/0.51 | -1.49 | -1.04 | -1.08 | +6.69/+1.27/+2.69 | no FA | +398 | +2051 | +495 | +1.65/+4.45/+1.10 | no |
| V3_vrp_high | 0.56/0.74/0.67 | +0.67 | -0.63 | -0.91 | +5.20/+1.57/+1.94 | no FA | +1036 | +1964 | +421 | -0.84/+1.83/+1.85 | no |
| V4_dvol_low | 0.67/0.90/0.88 | +0.94 | -0.29 | -0.09 | +2.57/+1.02/+1.03 | no SE | +986 | +710 | -52 | -1.91/+2.65/+0.68 | no |

Flags: EXCL coverage < 95%; FA B25 false alarm; SE single 2022 episode. Opposite sign is descriptive only.

## Redundancy (Spearman at the trades' signal bars)

| gate column | BTC atr_pct_roll | BTC drawdown ratio | rv30 | E0 gain by BTC-atr tercile (passes) |
|---|---|---|---|---|
| V1_dvol_high | +0.465 | -0.210 | +0.083 | — |
| V2_dvol_rising | +0.533 | -0.358 | -0.011 | — |
| V3_vrp_high | +0.234 | -0.084 | -0.289 | — |
| V4_dvol_low | +0.376 | -0.104 | +0.209 | — |

## Sizer view (047 stage-1: z90 > 0 split, side chosen on early)

| variable | side | gain E0 | gain late | p99 raw E0/late | strat gain E0/late | p99 strat E0/late | PASS |
|---|---|---|---|---|---|---|---|
| dvol | 0 | -2.13 | -0.50 | +7.53/+6.23 | -1.01/-0.10 | +5.59/+5.41 | no |
| dvol7 | 1 | +1.05 | +0.98 | +10.15/+5.34 | +1.66/+0.90 | +6.59/+5.32 | no |
| vrp | 1 | +0.59 | +1.55 | +7.18/+3.81 | +0.96/+0.12 | +5.76/+2.78 | no |

## Coverage of the trades' signal bars

| column | first | E0 | early | late |
|---|---|---|---|---|
| dvol | 2021-03-24 | 1.000 | 1.000 | 1.000 |
| rv30 | 2021-01-21 | 1.000 | 1.000 | 1.000 |
| dvol7 | 2021-03-31 | 1.000 | 1.000 | 1.000 |
| vrp | 2021-03-24 | 1.000 | 1.000 | 1.000 |
