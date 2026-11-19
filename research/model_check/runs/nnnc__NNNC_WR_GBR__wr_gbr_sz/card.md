# Model card: nnnc / NNNC_WR_GBR / plan wr_gbr_sz

## Verdict (trading): **MODEL_PASS**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | yes |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | yes |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: wr_gbr_sz/f02 pass (3465 bars, max diff +0.00000000), wr_gbr_sz/f03 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f04 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f05 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f06 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f07 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f08 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f09 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f10 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f11 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f12 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f13 pass (3850 bars, max diff +0.00000000), wr_gbr_sz/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['wr_gbr_sz/f02', 'wr_gbr_sz/f03', 'wr_gbr_sz/f04', 'wr_gbr_sz/f05', 'wr_gbr_sz/f06', 'wr_gbr_sz/f07', 'wr_gbr_sz/f08', 'wr_gbr_sz/f09', 'wr_gbr_sz/f10', 'wr_gbr_sz/f11', 'wr_gbr_sz/f12', 'wr_gbr_sz/f13', 'wr_gbr_sz/f14']
- warm-up parity (share of test bars with incomplete causal-input history): wr_gbr_sz/f02 0.000, wr_gbr_sz/f03 0.000, wr_gbr_sz/f04 0.000, wr_gbr_sz/f05 0.000, wr_gbr_sz/f06 0.000, wr_gbr_sz/f07 0.000, wr_gbr_sz/f08 0.000, wr_gbr_sz/f09 0.000, wr_gbr_sz/f10 0.000, wr_gbr_sz/f11 0.000, wr_gbr_sz/f12 0.000, wr_gbr_sz/f13 0.000, wr_gbr_sz/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5183 [+0.5039, +0.5328] | +0.5154 [+0.5021, +0.5286] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5131 [+0.4971, +0.5301] | +0.5101 [+0.4990, +0.5209] |
| tree | +0.5144 [+0.4917, +0.5398] | +0.5057 [+0.4886, +0.5218] |
| null | +0.5043 [+0.4905, +0.5191] | +0.5069 [+0.4933, +0.5207] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0326 [-0.0057, +0.0686] | +0.0341 [-0.0024, +0.0715] |
| model_minus_linear | +0.0052 [-0.0117, +0.0203] | +0.0053 [-0.0060, +0.0157] |
| model_minus_tree | +0.0039 [-0.0206, +0.0274] | +0.0097 [-0.0078, +0.0265] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7427 [+0.7306, +0.7546] | +0.7143 [+0.7047, +0.7234] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.6746 [+0.6623, +0.6865] | +0.6606 [+0.6513, +0.6704] |
| tree | +0.7350 [+0.7200, +0.7494] | +0.7090 [+0.6964, +0.7215] |
| null | +0.5013 [+0.4878, +0.5144] | +0.5039 [+0.4909, +0.5169] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.4203 [+0.3939, +0.4461] | +0.4301 [+0.4085, +0.4517] |
| model_minus_linear | +0.0681 [+0.0609, +0.0753] | +0.0537 [+0.0468, +0.0607] |
| model_minus_tree | +0.0077 [-0.0009, +0.0162] | +0.0053 [-0.0029, +0.0131] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.830; top-decile net +22.78 [-0.74, +46.32]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +8.56 | -1.44 |
| 2 | 51694 | -1.07 | -11.07 |
| 3 | 51694 | -4.36 | -14.36 |
| 4 | 51697 | -2.37 | -12.37 |
| 5 | 51692 | +6.25 | -3.75 |
| 6 | 51693 | +12.43 | +2.43 |
| 7 | 51694 | +13.02 | +3.02 |
| 8 | 51694 | +17.11 | +7.11 |
| 9 | 51694 | +16.02 | +6.02 |
| 10 | 51694 | +32.78 | +22.78 |

**late**: monotonicity +0.855; top-decile net -2.41 [-25.84, +20.92]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -13.95 | -23.95 |
| 2 | 60000 | -9.41 | -19.41 |
| 3 | 60000 | -6.69 | -16.69 |
| 4 | 60000 | -7.51 | -17.51 |
| 5 | 60000 | -9.28 | -19.28 |
| 6 | 60000 | -0.35 | -10.35 |
| 7 | 60000 | +0.43 | -9.57 |
| 8 | 60000 | -2.17 | -12.18 |
| 9 | 60000 | -0.60 | -10.60 |
| 10 | 60000 | +7.59 | -2.41 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5120 [+0.4990, +0.5260] | +0.5118 [+0.4991, +0.5242] |
| bbw_hi=True | +0.5265 [+0.5059, +0.5477] | +0.5191 [+0.4990, +0.5389] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5173 [+0.5031, +0.5316] | +0.5149 [+0.5014, +0.5282] |
| candidate=True | +0.5170 [+0.3769, +0.6435] | +0.5328 [+0.4348, +0.6198] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5257 [+0.5034, +0.5463] | +0.5296 [+0.5100, +0.5481] |
| pair=AVAX/USDT | +0.5102 [+0.4874, +0.5319] | +0.5011 [+0.4819, +0.5203] |
| pair=BCH/USDT | +0.5305 [+0.5097, +0.5518] | +0.5233 [+0.5050, +0.5411] |
| pair=DOT/USDT | +0.5112 [+0.4900, +0.5326] | +0.5207 [+0.5014, +0.5405] |
| pair=LINK/USDT | +0.4981 [+0.4739, +0.5201] | +0.5068 [+0.4853, +0.5265] |
| pair=LTC/USDT | +0.5195 [+0.4978, +0.5416] | +0.5111 [+0.4919, +0.5299] |
| pair=NEAR/USDT | +0.5194 [+0.4969, +0.5412] | +0.5368 [+0.5167, +0.5571] |
| pair=SOL/USDT | +0.5029 [+0.4782, +0.5267] | +0.4918 [+0.4716, +0.5120] |
| pair=XRP/USDT | +0.5261 [+0.5039, +0.5484] | +0.5105 [+0.4884, +0.5306] |
| pair=ZEC/USDT | +0.5449 [+0.5262, +0.5638] | +0.5232 [+0.5024, +0.5435] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5183 [+0.5039, +0.5328] | +0.5154 [+0.5021, +0.5286] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5146 [+0.4972, +0.5317] | +0.5224 [+0.5055, +0.5378] |
| volreg_on=True | +0.5217 [+0.4996, +0.5436] | +0.5063 [+0.4848, +0.5279] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| wr_gbr_sz/f02 | +0.210661 | False | +0.002085 | unavailable | unavailable |
| wr_gbr_sz/f03 | +0.234577 | False | +0.002045 | unavailable | unavailable |
| wr_gbr_sz/f04 | +0.239784 | False | +0.003238 | unavailable | unavailable |
| wr_gbr_sz/f05 | +0.233385 | False | +0.005662 | unavailable | unavailable |
| wr_gbr_sz/f06 | +0.240292 | False | +0.005517 | unavailable | unavailable |
| wr_gbr_sz/f07 | +0.248914 | False | +0.000866 | unavailable | unavailable |
| wr_gbr_sz/f08 | +0.246908 | False | +0.001459 | unavailable | unavailable |
| wr_gbr_sz/f09 | +0.242997 | False | +0.000125 | unavailable | unavailable |
| wr_gbr_sz/f10 | +0.244628 | False | +0.004460 | unavailable | unavailable |
| wr_gbr_sz/f11 | +0.246768 | False | +0.002942 | unavailable | unavailable |
| wr_gbr_sz/f12 | +0.236967 | False | +0.001723 | unavailable | unavailable |
| wr_gbr_sz/f13 | +0.232642 | False | +0.002199 | unavailable | unavailable |
| wr_gbr_sz/f14 | +0.233410 | False | +0.000836 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 87a0642187f16e63; commit 84612a44; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

