# Model card: nnnc / NNNC_AT_TCN / plan at_tcn

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | yes |
| early_ci_above_chance | no |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: at_tcn/f02 pass (3465 bars, max diff +0.00000000), at_tcn/f04 pass (3850 bars, max diff +0.00000000), at_tcn/f06 pass (3850 bars, max diff +0.00000000), at_tcn/f08 pass (3850 bars, max diff +0.00000000), at_tcn/f11 pass (3850 bars, max diff +0.00000000), at_tcn/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['at_tcn/f02']
- warm-up parity (share of test bars with incomplete causal-input history): at_tcn/f02 0.000, at_tcn/f04 0.000, at_tcn/f06 0.000, at_tcn/f08 0.000, at_tcn/f11 0.000, at_tcn/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4812 [+0.4474, +0.5154] | +0.5000 [+0.4646, +0.5344] |
| persistence | +0.4803 [+0.4445, +0.5151] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5020 [+0.4845, +0.5209] | +0.5042 [+0.4836, +0.5240] |
| tree | +0.5055 [+0.4853, +0.5268] | +0.5101 [+0.4876, +0.5306] |
| null | +0.4953 [+0.4653, +0.5246] | +0.5023 [+0.4668, +0.5377] |
| positive_control | +0.5814 [+0.5734, +0.5897] | +0.5851 [+0.5768, +0.5938] |
| model_minus_persistence | +0.0008 [-0.0409, +0.0453] | +0.0143 [-0.0330, +0.0591] |
| model_minus_linear | -0.0209 [-0.0467, +0.0048] | -0.0042 [-0.0292, +0.0193] |
| model_minus_tree | -0.0243 [-0.0453, -0.0027] | -0.0100 [-0.0326, +0.0125] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5347 [+0.5090, +0.5612] | +0.5415 [+0.5126, +0.5674] |
| persistence | +0.4847 [+0.4605, +0.5093] | +0.4906 [+0.4577, +0.5224] |
| linear | +0.5348 [+0.5207, +0.5501] | +0.5379 [+0.5218, +0.5540] |
| tree | +0.5503 [+0.5350, +0.5666] | +0.5558 [+0.5373, +0.5737] |
| null | +0.5101 [+0.4870, +0.5328] | +0.5159 [+0.4878, +0.5438] |
| positive_control | +0.6885 [+0.6831, +0.6939] | +0.6898 [+0.6845, +0.6956] |
| model_minus_persistence | +0.0500 [+0.0158, +0.0848] | +0.0509 [+0.0119, +0.0884] |
| model_minus_linear | -0.0001 [-0.0209, +0.0203] | +0.0036 [-0.0167, +0.0235] |
| model_minus_tree | -0.0156 [-0.0339, +0.0025] | -0.0143 [-0.0325, +0.0043] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.479; top-decile net -0.92 [-21.12, +18.40]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25774 | +46.77 | +36.77 |
| 2 | 25774 | +9.96 | -0.04 |
| 3 | 25774 | +13.71 | +3.71 |
| 4 | 25774 | -2.43 | -12.43 |
| 5 | 25774 | -7.90 | -17.90 |
| 6 | 25774 | -10.74 | -20.74 |
| 7 | 25774 | -11.58 | -21.58 |
| 8 | 25774 | -6.44 | -16.44 |
| 9 | 25774 | +3.14 | -6.86 |
| 10 | 25774 | +9.09 | -0.92 |

**late**: monotonicity -0.430; top-decile net -26.10 [-55.94, +2.18]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | +21.16 | +11.16 |
| 2 | 25440 | -5.53 | -15.53 |
| 3 | 25440 | -16.58 | -26.58 |
| 4 | 25440 | -11.56 | -21.56 |
| 5 | 25440 | -1.52 | -11.52 |
| 6 | 25440 | -3.08 | -13.09 |
| 7 | 25440 | -13.76 | -23.76 |
| 8 | 25440 | -12.78 | -22.78 |
| 9 | 25440 | -9.91 | -19.91 |
| 10 | 25440 | -16.10 | -26.10 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5020 [+0.4744, +0.5281] | +0.5004 [+0.4707, +0.5291] |
| bbw_hi=True | +0.4707 [+0.4267, +0.5127] | +0.4996 [+0.4587, +0.5385] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4812 [+0.4474, +0.5154] | +0.5000 [+0.4646, +0.5344] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4754 [+0.4265, +0.5260] | +0.5147 [+0.4616, +0.5655] |
| pair=AVAX/USDT | +0.4727 [+0.4260, +0.5162] | +0.4845 [+0.4380, +0.5309] |
| pair=BCH/USDT | +0.4841 [+0.4370, +0.5327] | +0.5011 [+0.4576, +0.5460] |
| pair=DOT/USDT | +0.4818 [+0.4316, +0.5306] | +0.4947 [+0.4406, +0.5407] |
| pair=LINK/USDT | +0.4890 [+0.4439, +0.5379] | +0.5142 [+0.4631, +0.5645] |
| pair=LTC/USDT | +0.4883 [+0.4398, +0.5348] | +0.5117 [+0.4554, +0.5667] |
| pair=NEAR/USDT | +0.4755 [+0.4225, +0.5283] | +0.4996 [+0.4455, +0.5503] |
| pair=SOL/USDT | +0.4666 [+0.4196, +0.5142] | +0.5025 [+0.4548, +0.5501] |
| pair=XRP/USDT | +0.4900 [+0.4397, +0.5386] | +0.4971 [+0.4486, +0.5431] |
| pair=ZEC/USDT | +0.4880 [+0.4406, +0.5366] | +0.4926 [+0.4393, +0.5462] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4812 [+0.4474, +0.5154] | +0.5000 [+0.4646, +0.5344] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5014 [+0.4678, +0.5341] | +0.5108 [+0.4754, +0.5453] |
| volreg_on=True | +0.4569 [+0.4030, +0.5095] | +0.4900 [+0.4384, +0.5405] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| at_tcn/f02 | +0.047817 | False | -0.011585 | unavailable | unavailable |
| at_tcn/f04 | +0.060480 | False | -0.040519 | unavailable | unavailable |
| at_tcn/f06 | +0.047233 | False | -0.024890 | unavailable | unavailable |
| at_tcn/f08 | +0.045811 | False | -0.037814 | unavailable | unavailable |
| at_tcn/f11 | +0.055739 | False | -0.016228 | unavailable | unavailable |
| at_tcn/f14 | +0.042987 | False | -0.016077 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 257740, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha f24cdc523607efd5; commit 63e1cf09; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

