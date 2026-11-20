# Model card: nnnc / NNNC_LS_FEXP / plan ls_fexp_es

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | yes |
| early_ci_above_chance | yes |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: ls_fexp_es/f02 pass (3465 bars, max diff +0.00000000), ls_fexp_es/f03 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f04 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f05 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f06 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f07 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f08 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f09 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f10 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f11 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f12 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f13 pass (3850 bars, max diff +0.00000000), ls_fexp_es/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ls_fexp_es/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ls_fexp_es/f02 0.000, ls_fexp_es/f03 0.000, ls_fexp_es/f04 0.000, ls_fexp_es/f05 0.000, ls_fexp_es/f06 0.000, ls_fexp_es/f07 0.000, ls_fexp_es/f08 0.000, ls_fexp_es/f09 0.000, ls_fexp_es/f10 0.000, ls_fexp_es/f11 0.000, ls_fexp_es/f12 0.000, ls_fexp_es/f13 0.000, ls_fexp_es/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5174 [+0.5002, +0.5337] | +0.5034 [+0.4878, +0.5189] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5201 [+0.5020, +0.5393] | +0.5024 [+0.4855, +0.5192] |
| tree | +0.5176 [+0.5006, +0.5345] | +0.5029 [+0.4870, +0.5187] |
| null | +0.5032 [+0.4876, +0.5197] | +0.4980 [+0.4813, +0.5151] |
| positive_control | +0.5631 [+0.5554, +0.5704] | +0.5667 [+0.5603, +0.5740] |
| model_minus_persistence | +0.0316 [-0.0027, +0.0656] | +0.0220 [-0.0126, +0.0581] |
| model_minus_linear | -0.0027 [-0.0132, +0.0082] | +0.0010 [-0.0092, +0.0109] |
| model_minus_tree | -0.0002 [-0.0077, +0.0072] | +0.0004 [-0.0064, +0.0072] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.8125 [+0.7998, +0.8250] | +0.7721 [+0.7594, +0.7838] |
| persistence | +0.4680 [+0.4422, +0.4950] | +0.4705 [+0.4431, +0.4971] |
| linear | +0.7411 [+0.7306, +0.7516] | +0.7239 [+0.7147, +0.7330] |
| tree | +0.8051 [+0.7940, +0.8163] | +0.7680 [+0.7564, +0.7788] |
| null | +0.5075 [+0.4948, +0.5208] | +0.5273 [+0.5145, +0.5411] |
| positive_control | +0.7504 [+0.7469, +0.7538] | +0.7445 [+0.7416, +0.7476] |
| model_minus_persistence | +0.3445 [+0.3129, +0.3755] | +0.3016 [+0.2696, +0.3344] |
| model_minus_linear | +0.0714 [+0.0598, +0.0832] | +0.0482 [+0.0359, +0.0598] |
| model_minus_tree | +0.0074 [+0.0033, +0.0115] | +0.0042 [+0.0004, +0.0077] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.673; top-decile net +44.68 [+13.64, +74.06]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +9.11 | -0.89 |
| 2 | 51694 | -0.37 | -10.37 |
| 3 | 51694 | -0.09 | -10.09 |
| 4 | 51694 | +2.40 | -7.60 |
| 5 | 51694 | -7.71 | -17.71 |
| 6 | 51694 | +3.85 | -6.15 |
| 7 | 51694 | +7.86 | -2.14 |
| 8 | 51694 | +12.71 | +2.71 |
| 9 | 51694 | +15.94 | +5.93 |
| 10 | 51694 | +54.68 | +44.68 |

**late**: monotonicity -0.273; top-decile net +12.50 [-21.23, +43.97]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -1.70 | -11.70 |
| 2 | 60000 | -2.62 | -12.62 |
| 3 | 60000 | -4.47 | -14.47 |
| 4 | 60000 | -5.63 | -15.63 |
| 5 | 60000 | -5.64 | -15.64 |
| 6 | 60000 | -9.65 | -19.65 |
| 7 | 60000 | -13.75 | -23.75 |
| 8 | 60000 | -15.74 | -25.74 |
| 9 | 60000 | -5.24 | -15.24 |
| 10 | 60000 | +22.50 | +12.50 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5113 [+0.4952, +0.5275] | +0.5089 [+0.4939, +0.5243] |
| bbw_hi=True | +0.5165 [+0.4956, +0.5374] | +0.5034 [+0.4839, +0.5222] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5174 [+0.5002, +0.5337] | +0.5034 [+0.4878, +0.5189] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5270 [+0.4952, +0.5587] | +0.5154 [+0.4867, +0.5434] |
| pair=AVAX/USDT | +0.5206 [+0.4884, +0.5544] | +0.5055 [+0.4790, +0.5325] |
| pair=BCH/USDT | +0.5039 [+0.4738, +0.5354] | +0.5020 [+0.4737, +0.5307] |
| pair=DOT/USDT | +0.5155 [+0.4841, +0.5468] | +0.5049 [+0.4765, +0.5330] |
| pair=LINK/USDT | +0.5249 [+0.4938, +0.5567] | +0.5037 [+0.4755, +0.5330] |
| pair=LTC/USDT | +0.5151 [+0.4807, +0.5486] | +0.4953 [+0.4644, +0.5270] |
| pair=NEAR/USDT | +0.5125 [+0.4834, +0.5420] | +0.5068 [+0.4775, +0.5353] |
| pair=SOL/USDT | +0.5268 [+0.4954, +0.5582] | +0.5038 [+0.4742, +0.5331] |
| pair=XRP/USDT | +0.5159 [+0.4830, +0.5497] | +0.5032 [+0.4737, +0.5346] |
| pair=ZEC/USDT | +0.5259 [+0.4935, +0.5579] | +0.5056 [+0.4756, +0.5365] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5174 [+0.5002, +0.5337] | +0.5034 [+0.4878, +0.5189] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5119 [+0.4936, +0.5310] | +0.5010 [+0.4835, +0.5180] |
| volreg_on=True | +0.5200 [+0.4938, +0.5468] | +0.5083 [+0.4836, +0.5332] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ls_fexp_es/f02 | +0.167314 | False | +0.002179 | unavailable | unavailable |
| ls_fexp_es/f03 | +0.188611 | False | +0.005347 | unavailable | unavailable |
| ls_fexp_es/f04 | +0.200356 | False | +0.008888 | unavailable | unavailable |
| ls_fexp_es/f05 | +0.192585 | False | -0.000759 | unavailable | unavailable |
| ls_fexp_es/f06 | +0.186390 | False | +0.003996 | unavailable | unavailable |
| ls_fexp_es/f07 | +0.197653 | False | +0.006858 | unavailable | unavailable |
| ls_fexp_es/f08 | +0.206676 | False | -0.006229 | unavailable | unavailable |
| ls_fexp_es/f09 | +0.188589 | False | +0.005308 | unavailable | unavailable |
| ls_fexp_es/f10 | +0.188355 | False | -0.000465 | unavailable | unavailable |
| ls_fexp_es/f11 | +0.194283 | False | -0.000276 | unavailable | unavailable |
| ls_fexp_es/f12 | +0.193104 | False | +0.004517 | unavailable | unavailable |
| ls_fexp_es/f13 | +0.178688 | False | -0.004927 | unavailable | unavailable |
| ls_fexp_es/f14 | +0.174892 | False | +0.004193 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 4b55eef7eb389bbf; commit daf36a9a; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

