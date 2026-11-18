# Model card: nnmt2 / NNMT2_LR_RI_TBA_BT_DIR_RS / plan 057_mt2drs

## Verdict (signal): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | no |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 057_mt2drs/f02 pass (3465 bars, max diff +0.00000000), 057_mt2drs/f03 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f04 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f05 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f06 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f07 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f08 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f09 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f10 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f11 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f12 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f13 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2drs/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2drs/f02 0.314, 057_mt2drs/f03 0.326, 057_mt2drs/f04 0.326, 057_mt2drs/f05 0.326, 057_mt2drs/f06 0.326, 057_mt2drs/f07 0.326, 057_mt2drs/f08 0.326, 057_mt2drs/f09 0.326, 057_mt2drs/f10 0.326, 057_mt2drs/f11 0.326, 057_mt2drs/f12 0.326, 057_mt2drs/f13 0.326, 057_mt2drs/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5220 [+0.4968, +0.5465] | +0.5195 [+0.4991, +0.5393] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5155 [+0.4921, +0.5387] | +0.5282 [+0.5057, +0.5504] |
| tree | +0.5205 [+0.4998, +0.5410] | +0.5223 [+0.5050, +0.5399] |
| null | +0.5044 [+0.4798, +0.5299] | +0.5031 [+0.4819, +0.5233] |
| positive_control | +0.6827 [+0.6759, +0.6895] | +0.6824 [+0.6764, +0.6887] |
| model_minus_persistence | +0.0363 [-0.0110, +0.0818] | +0.0382 [-0.0037, +0.0822] |
| model_minus_linear | +0.0065 [-0.0059, +0.0202] | -0.0087 [-0.0209, +0.0047] |
| model_minus_tree | +0.0015 [-0.0114, +0.0144] | -0.0028 [-0.0148, +0.0105] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5218 [+0.4964, +0.5465] | +0.5196 [+0.4991, +0.5396] |
| persistence | +0.4854 [+0.4598, +0.5121] | +0.4808 [+0.4537, +0.5068] |
| linear | +0.5155 [+0.4918, +0.5389] | +0.5289 [+0.5061, +0.5512] |
| tree | +0.5202 [+0.4994, +0.5409] | +0.5228 [+0.5053, +0.5406] |
| null | +0.5041 [+0.4793, +0.5297] | +0.5030 [+0.4816, +0.5234] |
| positive_control | +0.6827 [+0.6759, +0.6895] | +0.6824 [+0.6764, +0.6887] |
| model_minus_persistence | +0.0364 [-0.0112, +0.0823] | +0.0388 [-0.0034, +0.0832] |
| model_minus_linear | +0.0064 [-0.0061, +0.0202] | -0.0093 [-0.0216, +0.0042] |
| model_minus_tree | +0.0016 [-0.0114, +0.0147] | -0.0032 [-0.0153, +0.0102] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.806; top-decile net +32.77 [+2.46, +60.96]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +0.17 | -9.83 |
| 2 | 51694 | +3.76 | -6.24 |
| 3 | 51694 | +4.12 | -5.88 |
| 4 | 51694 | +1.30 | -8.70 |
| 5 | 51694 | +3.73 | -6.27 |
| 6 | 51695 | +3.22 | -6.78 |
| 7 | 51694 | +5.68 | -4.32 |
| 8 | 51693 | +13.12 | +3.12 |
| 9 | 51695 | +20.48 | +10.48 |
| 10 | 51693 | +42.77 | +32.77 |

**late**: monotonicity +0.988; top-decile net +4.36 [-31.99, +39.49]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -19.42 | -29.42 |
| 2 | 60000 | -10.08 | -20.08 |
| 3 | 60000 | -9.48 | -19.48 |
| 4 | 60001 | -7.01 | -17.01 |
| 5 | 59999 | -5.99 | -15.99 |
| 6 | 60000 | -6.70 | -16.70 |
| 7 | 60000 | -2.91 | -12.91 |
| 8 | 60001 | -1.24 | -11.24 |
| 9 | 59999 | +6.54 | -3.46 |
| 10 | 60000 | +14.36 | +4.36 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5075 [+0.4828, +0.5321] | +0.5184 [+0.4993, +0.5380] |
| bbw_hi=True | +0.5293 [+0.4993, +0.5579] | +0.5215 [+0.4966, +0.5463] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5178 [+0.4945, +0.5410] | +0.5180 [+0.4993, +0.5372] |
| candidate=True | +0.5382 [+0.4904, +0.5852] | +0.5305 [+0.4809, +0.5846] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5239 [+0.4916, +0.5544] | +0.5288 [+0.5021, +0.5555] |
| pair=AVAX/USDT | +0.5109 [+0.4749, +0.5430] | +0.5081 [+0.4794, +0.5368] |
| pair=BCH/USDT | +0.5347 [+0.4998, +0.5676] | +0.5241 [+0.4958, +0.5529] |
| pair=DOT/USDT | +0.5187 [+0.4834, +0.5527] | +0.5224 [+0.4953, +0.5505] |
| pair=LINK/USDT | +0.5079 [+0.4714, +0.5434] | +0.5143 [+0.4839, +0.5423] |
| pair=LTC/USDT | +0.5155 [+0.4793, +0.5495] | +0.5310 [+0.5027, +0.5616] |
| pair=NEAR/USDT | +0.5268 [+0.4923, +0.5622] | +0.5238 [+0.4945, +0.5524] |
| pair=SOL/USDT | +0.5290 [+0.4931, +0.5635] | +0.5071 [+0.4760, +0.5370] |
| pair=XRP/USDT | +0.5366 [+0.5045, +0.5706] | +0.5214 [+0.4902, +0.5512] |
| pair=ZEC/USDT | +0.5333 [+0.5010, +0.5642] | +0.5186 [+0.4866, +0.5521] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5203 [+0.4885, +0.5512] | +0.5150 [+0.4914, +0.5403] |
| short_warmup=True | +0.5255 [+0.4826, +0.5693] | +0.5291 [+0.4916, +0.5672] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5100 [+0.4804, +0.5394] | +0.5173 [+0.4951, +0.5400] |
| volreg_on=True | +0.5306 [+0.4913, +0.5684] | +0.5241 [+0.4928, +0.5568] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2drs/f02 | +0.031187 | False | +0.021593 | unavailable | unavailable |
| 057_mt2drs/f03 | +0.025331 | False | +0.030895 | unavailable | unavailable |
| 057_mt2drs/f04 | +0.022300 | False | +0.080191 | unavailable | unavailable |
| 057_mt2drs/f05 | +0.026666 | False | +0.060834 | unavailable | unavailable |
| 057_mt2drs/f06 | +0.029494 | False | -0.004754 | unavailable | unavailable |
| 057_mt2drs/f07 | +0.025687 | False | +0.039336 | unavailable | unavailable |
| 057_mt2drs/f08 | +0.024900 | False | +0.001557 | unavailable | unavailable |
| 057_mt2drs/f09 | +0.050270 | False | +0.057585 | unavailable | unavailable |
| 057_mt2drs/f10 | +0.041538 | False | +0.042406 | unavailable | unavailable |
| 057_mt2drs/f11 | +0.055051 | False | +0.008359 | unavailable | unavailable |
| 057_mt2drs/f12 | +0.032900 | False | +0.037065 | unavailable | unavailable |
| 057_mt2drs/f13 | +0.029230 | False | -0.026986 | unavailable | unavailable |
| 057_mt2drs/f14 | +0.027805 | False | +0.035115 | unavailable | unavailable |

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 057_mt2drs/f02 pass (3465 bars, max diff +0.00000000), 057_mt2drs/f03 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f04 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f05 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f06 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f07 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f08 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f09 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f10 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f11 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f12 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f13 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2drs/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2drs/f02 0.314, 057_mt2drs/f03 0.326, 057_mt2drs/f04 0.326, 057_mt2drs/f05 0.326, 057_mt2drs/f06 0.326, 057_mt2drs/f07 0.326, 057_mt2drs/f08 0.326, 057_mt2drs/f09 0.326, 057_mt2drs/f10 0.326, 057_mt2drs/f11 0.326, 057_mt2drs/f12 0.326, 057_mt2drs/f13 0.326, 057_mt2drs/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5198 [+0.4878, +0.5524] | +0.4988 [+0.4719, +0.5274] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5163 [+0.4894, +0.5444] | +0.4974 [+0.4735, +0.5214] |
| tree | +0.5135 [+0.4850, +0.5410] | +0.5057 [+0.4803, +0.5317] |
| null | +0.5037 [+0.4737, +0.5347] | +0.4971 [+0.4708, +0.5245] |
| positive_control | +0.5123 [+0.5052, +0.5195] | +0.5097 [+0.5034, +0.5159] |
| model_minus_persistence | +0.0341 [-0.0075, +0.0756] | +0.0174 [-0.0253, +0.0594] |
| model_minus_linear | +0.0035 [-0.0135, +0.0209] | +0.0014 [-0.0202, +0.0237] |
| model_minus_tree | +0.0063 [-0.0215, +0.0322] | -0.0069 [-0.0365, +0.0242] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9287 [+0.9205, +0.9369] | +0.9233 [+0.9158, +0.9311] |
| persistence | +0.4970 [+0.4722, +0.5227] | +0.4756 [+0.4533, +0.4972] |
| linear | +0.9154 [+0.9071, +0.9238] | +0.9092 [+0.9023, +0.9165] |
| tree | +0.9343 [+0.9266, +0.9423] | +0.9263 [+0.9196, +0.9334] |
| null | +0.5744 [+0.5534, +0.5970] | +0.5837 [+0.5622, +0.6030] |
| positive_control | +0.7544 [+0.7508, +0.7579] | +0.7555 [+0.7524, +0.7585] |
| model_minus_persistence | +0.4318 [+0.4036, +0.4595] | +0.4477 [+0.4221, +0.4739] |
| model_minus_linear | +0.0133 [+0.0093, +0.0172] | +0.0141 [+0.0099, +0.0182] |
| model_minus_tree | -0.0056 [-0.0086, -0.0027] | -0.0030 [-0.0057, -0.0002] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.952; top-decile net +32.46 [+5.44, +59.70]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -3.73 | -13.73 |
| 2 | 51694 | -2.31 | -12.31 |
| 3 | 51694 | -1.56 | -11.56 |
| 4 | 51694 | +1.35 | -8.65 |
| 5 | 51694 | +1.21 | -8.79 |
| 6 | 51694 | +0.07 | -9.94 |
| 7 | 51694 | +7.66 | -2.35 |
| 8 | 51694 | +17.02 | +7.02 |
| 9 | 51694 | +36.22 | +26.22 |
| 10 | 51694 | +42.46 | +32.46 |

**late**: monotonicity +0.176; top-decile net +11.89 [-19.52, +43.07]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60001 | -1.56 | -11.56 |
| 2 | 59999 | -2.37 | -12.37 |
| 3 | 60001 | -8.41 | -18.41 |
| 4 | 59999 | -6.60 | -16.60 |
| 5 | 60000 | -10.78 | -20.78 |
| 6 | 60000 | -14.27 | -24.27 |
| 7 | 60000 | -18.71 | -28.71 |
| 8 | 60000 | -6.28 | -16.27 |
| 9 | 60000 | +5.13 | -4.87 |
| 10 | 60000 | +21.89 | +11.89 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5088 [+0.4640, +0.5540] | +0.4952 [+0.4513, +0.5415] |
| bbw_hi=True | +0.5171 [+0.4815, +0.5507] | +0.5057 [+0.4767, +0.5334] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5155 [+0.4858, +0.5454] | +0.4951 [+0.4700, +0.5215] |
| candidate=True | +0.5006 [+0.4672, +0.5328] | +0.5127 [+0.4537, +0.5666] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5182 [+0.4773, +0.5569] | +0.4895 [+0.4559, +0.5229] |
| pair=AVAX/USDT | +0.5292 [+0.4848, +0.5710] | +0.5027 [+0.4690, +0.5364] |
| pair=BCH/USDT | +0.5156 [+0.4802, +0.5532] | +0.5050 [+0.4689, +0.5409] |
| pair=DOT/USDT | +0.5241 [+0.4788, +0.5698] | +0.4900 [+0.4558, +0.5251] |
| pair=LINK/USDT | +0.5194 [+0.4782, +0.5628] | +0.4938 [+0.4593, +0.5309] |
| pair=LTC/USDT | +0.5125 [+0.4678, +0.5565] | +0.5020 [+0.4639, +0.5430] |
| pair=NEAR/USDT | +0.5268 [+0.4856, +0.5662] | +0.4963 [+0.4618, +0.5307] |
| pair=SOL/USDT | +0.5342 [+0.4897, +0.5787] | +0.5047 [+0.4698, +0.5419] |
| pair=XRP/USDT | +0.5218 [+0.4766, +0.5702] | +0.4980 [+0.4588, +0.5397] |
| pair=ZEC/USDT | +0.5170 [+0.4841, +0.5525] | +0.5134 [+0.4791, +0.5502] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5290 [+0.4879, +0.5682] | +0.5003 [+0.4680, +0.5350] |
| short_warmup=True | +0.5000 [+0.4488, +0.5521] | +0.4963 [+0.4477, +0.5470] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4995 [+0.4608, +0.5351] | +0.4870 [+0.4522, +0.5224] |
| volreg_on=True | +0.5313 [+0.4894, +0.5733] | +0.5161 [+0.4808, +0.5541] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2drs/f02 | +0.254623 | False | +0.003283 | unavailable | unavailable |
| 057_mt2drs/f03 | +0.318995 | False | +0.004879 | unavailable | unavailable |
| 057_mt2drs/f04 | +0.352657 | False | +0.006150 | unavailable | unavailable |
| 057_mt2drs/f05 | +0.325912 | False | +0.002964 | unavailable | unavailable |
| 057_mt2drs/f06 | +0.345505 | False | +0.003456 | unavailable | unavailable |
| 057_mt2drs/f07 | +0.374414 | False | +0.006910 | unavailable | unavailable |
| 057_mt2drs/f08 | +0.372738 | False | +0.000364 | unavailable | unavailable |
| 057_mt2drs/f09 | +0.341085 | False | +0.002100 | unavailable | unavailable |
| 057_mt2drs/f10 | +0.323982 | False | -0.001595 | unavailable | unavailable |
| 057_mt2drs/f11 | +0.368277 | False | +0.005107 | unavailable | unavailable |
| 057_mt2drs/f12 | +0.351333 | False | +0.002841 | unavailable | unavailable |
| 057_mt2drs/f13 | +0.313745 | False | -0.002512 | unavailable | unavailable |
| 057_mt2drs/f14 | +0.284230 | False | +0.004879 | unavailable | unavailable |

## Verdict (vx16): **REFUSED_INSTRUMENT**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

Failed instrument checks: positive_control_above_chance[early], positive_control_above_chance[late]

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | no |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': False, 'late': False}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 057_mt2drs/f02 pass (3465 bars, max diff +0.00000000), 057_mt2drs/f03 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f04 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f05 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f06 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f07 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f08 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f09 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f10 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f11 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f12 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f13 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2drs/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2drs/f02 0.314, 057_mt2drs/f03 0.326, 057_mt2drs/f04 0.326, 057_mt2drs/f05 0.326, 057_mt2drs/f06 0.326, 057_mt2drs/f07 0.326, 057_mt2drs/f08 0.326, 057_mt2drs/f09 0.326, 057_mt2drs/f10 0.326, 057_mt2drs/f11 0.326, 057_mt2drs/f12 0.326, 057_mt2drs/f13 0.326, 057_mt2drs/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4853 [+0.4533, +0.5155] | +0.5001 [+0.4759, +0.5246] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4882 [+0.4634, +0.5115] | +0.4931 [+0.4720, +0.5141] |
| tree | +0.4840 [+0.4564, +0.5109] | +0.4991 [+0.4783, +0.5203] |
| null | +0.4928 [+0.4645, +0.5195] | +0.5000 [+0.4750, +0.5241] |
| positive_control | +0.4996 [+0.4951, +0.5042] | +0.5001 [+0.4965, +0.5037] |
| model_minus_persistence | -0.0005 [-0.0381, +0.0370] | +0.0188 [-0.0157, +0.0530] |
| model_minus_linear | -0.0029 [-0.0175, +0.0109] | +0.0070 [-0.0048, +0.0187] |
| model_minus_tree | +0.0013 [-0.0082, +0.0107] | +0.0011 [-0.0069, +0.0089] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6893 [+0.6614, +0.7173] | +0.7104 [+0.6862, +0.7353] |
| persistence | +0.4913 [+0.4702, +0.5119] | +0.4944 [+0.4693, +0.5178] |
| linear | +0.6459 [+0.6258, +0.6657] | +0.6460 [+0.6260, +0.6641] |
| tree | +0.6978 [+0.6731, +0.7224] | +0.6985 [+0.6774, +0.7181] |
| null | +0.5397 [+0.5120, +0.5681] | +0.5841 [+0.5593, +0.6097] |
| positive_control | +0.6837 [+0.6799, +0.6879] | +0.6818 [+0.6785, +0.6853] |
| model_minus_persistence | +0.1980 [+0.1634, +0.2334] | +0.2160 [+0.1839, +0.2509] |
| model_minus_linear | +0.0434 [+0.0298, +0.0579] | +0.0644 [+0.0512, +0.0773] |
| model_minus_tree | -0.0086 [-0.0166, -0.0002] | +0.0119 [+0.0031, +0.0204] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.964; top-decile net -10.02 [-25.12, +4.66]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +55.87 | +45.87 |
| 2 | 51694 | +14.27 | +4.27 |
| 3 | 51694 | +13.42 | +3.42 |
| 4 | 51694 | +7.90 | -2.10 |
| 5 | 51694 | +6.89 | -3.11 |
| 6 | 51694 | +3.87 | -6.13 |
| 7 | 51694 | +3.85 | -6.14 |
| 8 | 51694 | -0.17 | -10.17 |
| 9 | 51694 | -7.50 | -17.50 |
| 10 | 51694 | -0.02 | -10.02 |

**late**: monotonicity -0.333; top-decile net -0.01 [-17.60, +17.18]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +12.96 | +2.96 |
| 2 | 60000 | -0.88 | -10.88 |
| 3 | 60000 | -4.67 | -14.67 |
| 4 | 60000 | -7.52 | -17.52 |
| 5 | 60000 | -7.32 | -17.32 |
| 6 | 60000 | -14.28 | -24.28 |
| 7 | 60000 | -15.44 | -25.44 |
| 8 | 60000 | -8.10 | -18.10 |
| 9 | 60000 | -6.68 | -16.68 |
| 10 | 60000 | +9.99 | -0.01 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4991 [+0.4719, +0.5266] | +0.5053 [+0.4811, +0.5291] |
| bbw_hi=True | +0.4838 [+0.4500, +0.5192] | +0.4947 [+0.4695, +0.5211] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4905 [+0.4620, +0.5161] | +0.5028 [+0.4802, +0.5255] |
| candidate=True | +0.4777 [+0.4269, +0.5319] | +0.4857 [+0.4366, +0.5375] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4925 [+0.4517, +0.5343] | +0.5058 [+0.4673, +0.5466] |
| pair=AVAX/USDT | +0.4722 [+0.4331, +0.5128] | +0.4988 [+0.4629, +0.5364] |
| pair=BCH/USDT | +0.4926 [+0.4540, +0.5298] | +0.5028 [+0.4681, +0.5367] |
| pair=DOT/USDT | +0.4768 [+0.4360, +0.5181] | +0.5006 [+0.4658, +0.5352] |
| pair=LINK/USDT | +0.4873 [+0.4485, +0.5279] | +0.4952 [+0.4589, +0.5326] |
| pair=LTC/USDT | +0.5003 [+0.4620, +0.5392] | +0.5078 [+0.4720, +0.5450] |
| pair=NEAR/USDT | +0.4803 [+0.4378, +0.5220] | +0.5053 [+0.4669, +0.5445] |
| pair=SOL/USDT | +0.4647 [+0.4234, +0.5065] | +0.4889 [+0.4539, +0.5249] |
| pair=XRP/USDT | +0.4783 [+0.4348, +0.5198] | +0.4947 [+0.4613, +0.5293] |
| pair=ZEC/USDT | +0.5013 [+0.4641, +0.5403] | +0.5079 [+0.4668, +0.5463] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4834 [+0.4442, +0.5224] | +0.4993 [+0.4693, +0.5299] |
| short_warmup=True | +0.4895 [+0.4401, +0.5369] | +0.5015 [+0.4587, +0.5423] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5116 [+0.4824, +0.5417] | +0.5075 [+0.4816, +0.5329] |
| volreg_on=True | +0.4685 [+0.4278, +0.5122] | +0.4885 [+0.4540, +0.5210] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2drs/f02 | +0.168092 | False | -0.006188 | unavailable | unavailable |
| 057_mt2drs/f03 | +0.121619 | False | -0.006482 | unavailable | unavailable |
| 057_mt2drs/f04 | +0.124380 | False | -0.016638 | unavailable | unavailable |
| 057_mt2drs/f05 | +0.123936 | False | -0.008327 | unavailable | unavailable |
| 057_mt2drs/f06 | +0.140061 | False | -0.006077 | unavailable | unavailable |
| 057_mt2drs/f07 | +0.140160 | False | -0.017958 | unavailable | unavailable |
| 057_mt2drs/f08 | +0.122152 | False | -0.006495 | unavailable | unavailable |
| 057_mt2drs/f09 | +0.153478 | False | +0.002624 | unavailable | unavailable |
| 057_mt2drs/f10 | +0.193615 | False | +0.004040 | unavailable | unavailable |
| 057_mt2drs/f11 | +0.202800 | False | -0.001879 | unavailable | unavailable |
| 057_mt2drs/f12 | +0.193870 | False | -0.005100 | unavailable | unavailable |
| 057_mt2drs/f13 | +0.192376 | False | +0.004097 | unavailable | unavailable |
| 057_mt2drs/f14 | +0.186505 | False | -0.007135 | unavailable | unavailable |

## Verdict (vx192): **REFUSED_INSTRUMENT**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

Failed instrument checks: positive_control_above_chance[early], positive_control_above_chance[late]

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | no |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': False, 'late': False}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 057_mt2drs/f02 pass (3465 bars, max diff +0.00000000), 057_mt2drs/f03 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f04 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f05 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f06 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f07 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f08 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f09 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f10 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f11 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f12 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f13 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2drs/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2drs/f02 0.314, 057_mt2drs/f03 0.326, 057_mt2drs/f04 0.326, 057_mt2drs/f05 0.326, 057_mt2drs/f06 0.326, 057_mt2drs/f07 0.326, 057_mt2drs/f08 0.326, 057_mt2drs/f09 0.326, 057_mt2drs/f10 0.326, 057_mt2drs/f11 0.326, 057_mt2drs/f12 0.326, 057_mt2drs/f13 0.326, 057_mt2drs/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4825 [+0.4485, +0.5157] | +0.4973 [+0.4703, +0.5250] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4864 [+0.4596, +0.5125] | +0.4955 [+0.4719, +0.5195] |
| tree | +0.4841 [+0.4520, +0.5142] | +0.4995 [+0.4757, +0.5240] |
| null | +0.4891 [+0.4581, +0.5190] | +0.4984 [+0.4716, +0.5249] |
| positive_control | +0.4988 [+0.4906, +0.5068] | +0.5009 [+0.4936, +0.5081] |
| model_minus_persistence | -0.0032 [-0.0443, +0.0375] | +0.0160 [-0.0212, +0.0524] |
| model_minus_linear | -0.0039 [-0.0148, +0.0069] | +0.0018 [-0.0077, +0.0115] |
| model_minus_tree | -0.0016 [-0.0100, +0.0065] | -0.0022 [-0.0083, +0.0039] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7751 [+0.7399, +0.8113] | +0.8101 [+0.7788, +0.8417] |
| persistence | +0.4851 [+0.4627, +0.5080] | +0.5025 [+0.4755, +0.5292] |
| linear | +0.7305 [+0.7041, +0.7573] | +0.7361 [+0.7096, +0.7624] |
| tree | +0.7782 [+0.7450, +0.8103] | +0.7924 [+0.7651, +0.8206] |
| null | +0.5433 [+0.5077, +0.5785] | +0.5846 [+0.5543, +0.6155] |
| positive_control | +0.6845 [+0.6768, +0.6929] | +0.6845 [+0.6768, +0.6927] |
| model_minus_persistence | +0.2900 [+0.2491, +0.3307] | +0.3077 [+0.2695, +0.3502] |
| model_minus_linear | +0.0446 [+0.0313, +0.0590] | +0.0740 [+0.0622, +0.0862] |
| model_minus_tree | -0.0032 [-0.0126, +0.0060] | +0.0177 [+0.0103, +0.0249] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.903; top-decile net -9.30 [-23.41, +5.04]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +53.62 | +43.62 |
| 2 | 51694 | +20.64 | +10.64 |
| 3 | 51694 | +17.29 | +7.29 |
| 4 | 51694 | +7.66 | -2.34 |
| 5 | 51694 | +1.40 | -8.60 |
| 6 | 51694 | -0.12 | -10.12 |
| 7 | 51694 | +1.39 | -8.61 |
| 8 | 51694 | -1.96 | -11.96 |
| 9 | 51694 | -2.25 | -12.25 |
| 10 | 51694 | +0.70 | -9.30 |

**late**: monotonicity -0.273; top-decile net -8.14 [-26.41, +9.47]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +18.73 | +8.73 |
| 2 | 60000 | +8.13 | -1.87 |
| 3 | 60000 | -4.70 | -14.70 |
| 4 | 60000 | -11.59 | -21.59 |
| 5 | 60000 | -15.92 | -25.92 |
| 6 | 60000 | -14.44 | -24.44 |
| 7 | 60000 | -8.97 | -18.97 |
| 8 | 60000 | -8.62 | -18.62 |
| 9 | 60000 | -6.42 | -16.42 |
| 10 | 60000 | +1.86 | -8.14 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4975 [+0.4673, +0.5270] | +0.5022 [+0.4779, +0.5269] |
| bbw_hi=True | +0.4800 [+0.4414, +0.5185] | +0.4895 [+0.4607, +0.5201] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4877 [+0.4564, +0.5163] | +0.5005 [+0.4753, +0.5261] |
| candidate=True | +0.4727 [+0.4185, +0.5312] | +0.4728 [+0.4164, +0.5297] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4898 [+0.4456, +0.5337] | +0.5030 [+0.4636, +0.5457] |
| pair=AVAX/USDT | +0.4648 [+0.4227, +0.5077] | +0.4956 [+0.4566, +0.5365] |
| pair=BCH/USDT | +0.4947 [+0.4534, +0.5344] | +0.5038 [+0.4674, +0.5406] |
| pair=DOT/USDT | +0.4723 [+0.4265, +0.5182] | +0.4988 [+0.4630, +0.5358] |
| pair=LINK/USDT | +0.4893 [+0.4468, +0.5326] | +0.5005 [+0.4621, +0.5404] |
| pair=LTC/USDT | +0.5010 [+0.4592, +0.5416] | +0.5062 [+0.4694, +0.5454] |
| pair=NEAR/USDT | +0.4756 [+0.4313, +0.5200] | +0.5005 [+0.4602, +0.5414] |
| pair=SOL/USDT | +0.4634 [+0.4199, +0.5104] | +0.4850 [+0.4462, +0.5247] |
| pair=XRP/USDT | +0.4776 [+0.4292, +0.5216] | +0.4890 [+0.4508, +0.5282] |
| pair=ZEC/USDT | +0.4910 [+0.4513, +0.5304] | +0.4963 [+0.4531, +0.5366] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4784 [+0.4365, +0.5211] | +0.4979 [+0.4644, +0.5319] |
| short_warmup=True | +0.4918 [+0.4400, +0.5417] | +0.4957 [+0.4498, +0.5406] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5081 [+0.4783, +0.5388] | +0.5046 [+0.4770, +0.5321] |
| volreg_on=True | +0.4674 [+0.4229, +0.5144] | +0.4833 [+0.4452, +0.5205] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2drs/f02 | +0.234885 | False | -0.003926 | unavailable | unavailable |
| 057_mt2drs/f03 | +0.186866 | False | -0.005256 | unavailable | unavailable |
| 057_mt2drs/f04 | +0.242005 | False | -0.007971 | unavailable | unavailable |
| 057_mt2drs/f05 | +0.232944 | False | -0.003243 | unavailable | unavailable |
| 057_mt2drs/f06 | +0.251509 | False | -0.003739 | unavailable | unavailable |
| 057_mt2drs/f07 | +0.253762 | False | -0.010792 | unavailable | unavailable |
| 057_mt2drs/f08 | +0.230390 | False | -0.002773 | unavailable | unavailable |
| 057_mt2drs/f09 | +0.266716 | False | -0.000687 | unavailable | unavailable |
| 057_mt2drs/f10 | +0.265713 | False | +0.001816 | unavailable | unavailable |
| 057_mt2drs/f11 | +0.277261 | False | -0.003987 | unavailable | unavailable |
| 057_mt2drs/f12 | +0.267973 | False | -0.003679 | unavailable | unavailable |
| 057_mt2drs/f13 | +0.265646 | False | +0.002286 | unavailable | unavailable |
| 057_mt2drs/f14 | +0.261451 | False | -0.006329 | unavailable | unavailable |

## Verdict (vx48): **REFUSED_INSTRUMENT**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

Failed instrument checks: positive_control_above_chance[early], positive_control_above_chance[late]

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | no |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': False, 'late': False}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 057_mt2drs/f02 pass (3465 bars, max diff +0.00000000), 057_mt2drs/f03 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f04 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f05 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f06 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f07 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f08 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f09 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f10 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f11 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f12 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f13 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2drs/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2drs/f02 0.314, 057_mt2drs/f03 0.326, 057_mt2drs/f04 0.326, 057_mt2drs/f05 0.326, 057_mt2drs/f06 0.326, 057_mt2drs/f07 0.326, 057_mt2drs/f08 0.326, 057_mt2drs/f09 0.326, 057_mt2drs/f10 0.326, 057_mt2drs/f11 0.326, 057_mt2drs/f12 0.326, 057_mt2drs/f13 0.326, 057_mt2drs/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4824 [+0.4499, +0.5137] | +0.4992 [+0.4748, +0.5244] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4872 [+0.4617, +0.5119] | +0.4946 [+0.4732, +0.5164] |
| tree | +0.4848 [+0.4561, +0.5120] | +0.4985 [+0.4772, +0.5206] |
| null | +0.4902 [+0.4604, +0.5185] | +0.4985 [+0.4737, +0.5225] |
| positive_control | +0.4997 [+0.4934, +0.5061] | +0.5011 [+0.4962, +0.5064] |
| model_minus_persistence | -0.0034 [-0.0442, +0.0364] | +0.0179 [-0.0173, +0.0526] |
| model_minus_linear | -0.0048 [-0.0181, +0.0085] | +0.0046 [-0.0060, +0.0153] |
| model_minus_tree | -0.0024 [-0.0122, +0.0066] | +0.0007 [-0.0059, +0.0075] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7373 [+0.7057, +0.7690] | +0.7803 [+0.7521, +0.8086] |
| persistence | +0.4905 [+0.4688, +0.5130] | +0.5006 [+0.4732, +0.5260] |
| linear | +0.6946 [+0.6721, +0.7168] | +0.7115 [+0.6879, +0.7337] |
| tree | +0.7488 [+0.7210, +0.7769] | +0.7683 [+0.7437, +0.7919] |
| null | +0.5541 [+0.5229, +0.5856] | +0.6070 [+0.5790, +0.6358] |
| positive_control | +0.6853 [+0.6799, +0.6912] | +0.6836 [+0.6788, +0.6889] |
| model_minus_persistence | +0.2468 [+0.2096, +0.2859] | +0.2797 [+0.2432, +0.3185] |
| model_minus_linear | +0.0427 [+0.0286, +0.0577] | +0.0688 [+0.0565, +0.0813] |
| model_minus_tree | -0.0115 [-0.0205, -0.0025] | +0.0120 [+0.0043, +0.0198] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.867; top-decile net -10.58 [-25.49, +3.88]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +54.67 | +44.67 |
| 2 | 51694 | +22.56 | +12.56 |
| 3 | 51694 | +8.34 | -1.66 |
| 4 | 51694 | +9.61 | -0.40 |
| 5 | 51694 | +7.96 | -2.04 |
| 6 | 51694 | -1.74 | -11.74 |
| 7 | 51694 | +2.86 | -7.14 |
| 8 | 51694 | -1.24 | -11.24 |
| 9 | 51694 | -4.06 | -14.06 |
| 10 | 51694 | -0.58 | -10.58 |

**late**: monotonicity -0.224; top-decile net -3.87 [-21.86, +13.55]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +10.56 | +0.56 |
| 2 | 60000 | +3.20 | -6.80 |
| 3 | 60000 | -5.50 | -15.50 |
| 4 | 60000 | -4.39 | -14.39 |
| 5 | 60000 | -9.89 | -19.89 |
| 6 | 60000 | -12.71 | -22.71 |
| 7 | 60000 | -16.20 | -26.20 |
| 8 | 60000 | -9.16 | -19.16 |
| 9 | 60000 | -3.98 | -13.97 |
| 10 | 60000 | +6.13 | -3.87 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4950 [+0.4659, +0.5248] | +0.5034 [+0.4816, +0.5261] |
| bbw_hi=True | +0.4815 [+0.4450, +0.5193] | +0.4933 [+0.4669, +0.5217] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4875 [+0.4578, +0.5147] | +0.5021 [+0.4793, +0.5256] |
| candidate=True | +0.4693 [+0.4084, +0.5337] | +0.4844 [+0.4327, +0.5375] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4857 [+0.4442, +0.5283] | +0.5048 [+0.4666, +0.5458] |
| pair=AVAX/USDT | +0.4695 [+0.4305, +0.5117] | +0.4974 [+0.4602, +0.5366] |
| pair=BCH/USDT | +0.4899 [+0.4490, +0.5279] | +0.5063 [+0.4714, +0.5411] |
| pair=DOT/USDT | +0.4746 [+0.4303, +0.5197] | +0.5000 [+0.4659, +0.5344] |
| pair=LINK/USDT | +0.4842 [+0.4426, +0.5271] | +0.4949 [+0.4577, +0.5338] |
| pair=LTC/USDT | +0.5004 [+0.4586, +0.5387] | +0.5064 [+0.4706, +0.5434] |
| pair=NEAR/USDT | +0.4756 [+0.4324, +0.5187] | +0.5005 [+0.4611, +0.5401] |
| pair=SOL/USDT | +0.4623 [+0.4199, +0.5076] | +0.4894 [+0.4529, +0.5277] |
| pair=XRP/USDT | +0.4786 [+0.4325, +0.5209] | +0.4937 [+0.4575, +0.5303] |
| pair=ZEC/USDT | +0.4982 [+0.4605, +0.5377] | +0.5055 [+0.4643, +0.5438] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4786 [+0.4386, +0.5201] | +0.4991 [+0.4673, +0.5298] |
| short_warmup=True | +0.4910 [+0.4396, +0.5397] | +0.4991 [+0.4552, +0.5405] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5071 [+0.4770, +0.5374] | +0.5068 [+0.4810, +0.5320] |
| volreg_on=True | +0.4675 [+0.4248, +0.5129] | +0.4860 [+0.4501, +0.5198] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2drs/f02 | +0.210524 | False | -0.004730 | unavailable | unavailable |
| 057_mt2drs/f03 | +0.155589 | False | -0.005662 | unavailable | unavailable |
| 057_mt2drs/f04 | +0.156819 | False | -0.012113 | unavailable | unavailable |
| 057_mt2drs/f05 | +0.208218 | False | -0.003934 | unavailable | unavailable |
| 057_mt2drs/f06 | +0.225016 | False | -0.004172 | unavailable | unavailable |
| 057_mt2drs/f07 | +0.225129 | False | -0.012894 | unavailable | unavailable |
| 057_mt2drs/f08 | +0.200254 | False | -0.002272 | unavailable | unavailable |
| 057_mt2drs/f09 | +0.236326 | False | +0.001627 | unavailable | unavailable |
| 057_mt2drs/f10 | +0.240003 | False | +0.002332 | unavailable | unavailable |
| 057_mt2drs/f11 | +0.245991 | False | -0.002601 | unavailable | unavailable |
| 057_mt2drs/f12 | +0.245495 | False | -0.003713 | unavailable | unavailable |
| 057_mt2drs/f13 | +0.242093 | False | +0.002741 | unavailable | unavailable |
| 057_mt2drs/f14 | +0.237315 | False | -0.005709 | unavailable | unavailable |

## Verdict (vx8): **REFUSED_INSTRUMENT**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

Failed instrument checks: positive_control_above_chance[early], positive_control_above_chance[late]

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': False, 'late': False}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 057_mt2drs/f02 pass (3465 bars, max diff +0.00000000), 057_mt2drs/f03 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f04 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f05 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f06 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f07 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f08 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f09 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f10 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f11 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f12 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f13 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2drs/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2drs/f02 0.314, 057_mt2drs/f03 0.326, 057_mt2drs/f04 0.326, 057_mt2drs/f05 0.326, 057_mt2drs/f06 0.326, 057_mt2drs/f07 0.326, 057_mt2drs/f08 0.326, 057_mt2drs/f09 0.326, 057_mt2drs/f10 0.326, 057_mt2drs/f11 0.326, 057_mt2drs/f12 0.326, 057_mt2drs/f13 0.326, 057_mt2drs/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4898 [+0.4592, +0.5183] | +0.5023 [+0.4788, +0.5261] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4895 [+0.4646, +0.5128] | +0.4914 [+0.4701, +0.5121] |
| tree | +0.4845 [+0.4572, +0.5112] | +0.4999 [+0.4795, +0.5203] |
| null | +0.4954 [+0.4688, +0.5205] | +0.5015 [+0.4782, +0.5252] |
| positive_control | +0.4997 [+0.4960, +0.5033] | +0.5004 [+0.4974, +0.5034] |
| model_minus_persistence | +0.0040 [-0.0326, +0.0395] | +0.0210 [-0.0127, +0.0545] |
| model_minus_linear | +0.0003 [-0.0112, +0.0114] | +0.0109 [+0.0000, +0.0223] |
| model_minus_tree | +0.0053 [-0.0064, +0.0165] | +0.0024 [-0.0061, +0.0113] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6429 [+0.6196, +0.6657] | +0.6511 [+0.6300, +0.6719] |
| persistence | +0.4957 [+0.4751, +0.5165] | +0.4956 [+0.4720, +0.5180] |
| linear | +0.6067 [+0.5881, +0.6256] | +0.5951 [+0.5772, +0.6117] |
| tree | +0.6536 [+0.6309, +0.6765] | +0.6449 [+0.6268, +0.6613] |
| null | +0.5234 [+0.4983, +0.5476] | +0.5513 [+0.5298, +0.5742] |
| positive_control | +0.6841 [+0.6809, +0.6873] | +0.6824 [+0.6797, +0.6851] |
| model_minus_persistence | +0.1472 [+0.1176, +0.1779] | +0.1555 [+0.1275, +0.1860] |
| model_minus_linear | +0.0362 [+0.0264, +0.0460] | +0.0560 [+0.0447, +0.0675] |
| model_minus_tree | -0.0107 [-0.0207, -0.0016] | +0.0062 [-0.0025, +0.0151] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -1.000; top-decile net -13.67 [-29.69, +1.66]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +46.69 | +36.69 |
| 2 | 51694 | +15.84 | +5.83 |
| 3 | 51694 | +12.46 | +2.46 |
| 4 | 51694 | +11.84 | +1.84 |
| 5 | 51694 | +6.47 | -3.53 |
| 6 | 51694 | +6.20 | -3.80 |
| 7 | 51694 | +2.85 | -7.15 |
| 8 | 51694 | -0.11 | -10.11 |
| 9 | 51694 | -0.20 | -10.20 |
| 10 | 51694 | -3.67 | -13.67 |

**late**: monotonicity -0.115; top-decile net -6.03 [-23.54, +10.55]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +13.78 | +3.78 |
| 2 | 60000 | -3.79 | -13.79 |
| 3 | 60000 | -6.91 | -16.91 |
| 4 | 60000 | -9.41 | -19.41 |
| 5 | 60000 | -8.47 | -18.47 |
| 6 | 60000 | -10.76 | -20.75 |
| 7 | 60000 | -11.90 | -21.90 |
| 8 | 60000 | -4.61 | -14.61 |
| 9 | 60000 | -3.85 | -13.85 |
| 10 | 60000 | +3.97 | -6.03 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5073 [+0.4815, +0.5316] | +0.5089 [+0.4861, +0.5311] |
| bbw_hi=True | +0.4890 [+0.4562, +0.5227] | +0.4951 [+0.4702, +0.5204] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4947 [+0.4683, +0.5191] | +0.5048 [+0.4833, +0.5269] |
| candidate=True | +0.4979 [+0.4506, +0.5459] | +0.4899 [+0.4375, +0.5438] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4908 [+0.4510, +0.5292] | +0.5065 [+0.4705, +0.5442] |
| pair=AVAX/USDT | +0.4820 [+0.4461, +0.5202] | +0.5033 [+0.4682, +0.5382] |
| pair=BCH/USDT | +0.4972 [+0.4579, +0.5332] | +0.5067 [+0.4745, +0.5377] |
| pair=DOT/USDT | +0.4831 [+0.4445, +0.5238] | +0.5011 [+0.4694, +0.5345] |
| pair=LINK/USDT | +0.4916 [+0.4534, +0.5297] | +0.4961 [+0.4613, +0.5329] |
| pair=LTC/USDT | +0.5098 [+0.4715, +0.5472] | +0.5095 [+0.4749, +0.5461] |
| pair=NEAR/USDT | +0.4834 [+0.4446, +0.5229] | +0.5087 [+0.4732, +0.5457] |
| pair=SOL/USDT | +0.4716 [+0.4322, +0.5124] | +0.4912 [+0.4578, +0.5253] |
| pair=XRP/USDT | +0.4792 [+0.4367, +0.5211] | +0.4966 [+0.4638, +0.5309] |
| pair=ZEC/USDT | +0.5003 [+0.4642, +0.5363] | +0.5099 [+0.4707, +0.5467] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4890 [+0.4530, +0.5255] | +0.5022 [+0.4731, +0.5320] |
| short_warmup=True | +0.4919 [+0.4416, +0.5409] | +0.5021 [+0.4602, +0.5401] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5149 [+0.4877, +0.5421] | +0.5105 [+0.4858, +0.5358] |
| volreg_on=True | +0.4738 [+0.4322, +0.5166] | +0.4888 [+0.4554, +0.5216] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2drs/f02 | +0.091213 | False | -0.012755 | unavailable | unavailable |
| 057_mt2drs/f03 | +0.090324 | False | -0.007094 | unavailable | unavailable |
| 057_mt2drs/f04 | +0.093939 | False | -0.018722 | unavailable | unavailable |
| 057_mt2drs/f05 | +0.094463 | False | -0.010315 | unavailable | unavailable |
| 057_mt2drs/f06 | +0.104468 | False | -0.008990 | unavailable | unavailable |
| 057_mt2drs/f07 | +0.106253 | False | -0.019506 | unavailable | unavailable |
| 057_mt2drs/f08 | +0.097534 | False | -0.012021 | unavailable | unavailable |
| 057_mt2drs/f09 | +0.119545 | False | +0.000225 | unavailable | unavailable |
| 057_mt2drs/f10 | +0.116036 | False | +0.009764 | unavailable | unavailable |
| 057_mt2drs/f11 | +0.122099 | False | -0.003627 | unavailable | unavailable |
| 057_mt2drs/f12 | +0.113541 | False | -0.007804 | unavailable | unavailable |
| 057_mt2drs/f13 | +0.110245 | False | +0.009664 | unavailable | unavailable |
| 057_mt2drs/f14 | +0.144773 | False | -0.010125 | unavailable | unavailable |

## Verdict (vx96): **REFUSED_INSTRUMENT**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

Failed instrument checks: positive_control_above_chance[early], positive_control_above_chance[late]

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | no |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': False, 'late': False}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 057_mt2drs/f02 pass (3465 bars, max diff +0.00000000), 057_mt2drs/f03 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f04 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f05 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f06 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f07 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f08 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f09 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f10 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f11 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f12 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f13 pass (3850 bars, max diff +0.00000000), 057_mt2drs/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2drs/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2drs/f02 0.314, 057_mt2drs/f03 0.326, 057_mt2drs/f04 0.326, 057_mt2drs/f05 0.326, 057_mt2drs/f06 0.326, 057_mt2drs/f07 0.326, 057_mt2drs/f08 0.326, 057_mt2drs/f09 0.326, 057_mt2drs/f10 0.326, 057_mt2drs/f11 0.326, 057_mt2drs/f12 0.326, 057_mt2drs/f13 0.326, 057_mt2drs/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4837 [+0.4493, +0.5160] | +0.4986 [+0.4728, +0.5254] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4861 [+0.4598, +0.5117] | +0.4947 [+0.4723, +0.5179] |
| tree | +0.4835 [+0.4524, +0.5125] | +0.4984 [+0.4755, +0.5218] |
| null | +0.4894 [+0.4586, +0.5193] | +0.4983 [+0.4723, +0.5238] |
| positive_control | +0.4999 [+0.4926, +0.5073] | +0.5005 [+0.4946, +0.5067] |
| model_minus_persistence | -0.0020 [-0.0432, +0.0378] | +0.0173 [-0.0193, +0.0538] |
| model_minus_linear | -0.0024 [-0.0143, +0.0095] | +0.0040 [-0.0060, +0.0140] |
| model_minus_tree | +0.0002 [-0.0094, +0.0093] | +0.0002 [-0.0063, +0.0068] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7519 [+0.7182, +0.7852] | +0.7906 [+0.7603, +0.8219] |
| persistence | +0.4778 [+0.4557, +0.5010] | +0.4998 [+0.4728, +0.5264] |
| linear | +0.7074 [+0.6831, +0.7322] | +0.7192 [+0.6948, +0.7445] |
| tree | +0.7605 [+0.7292, +0.7919] | +0.7787 [+0.7532, +0.8051] |
| null | +0.5462 [+0.5127, +0.5788] | +0.5915 [+0.5609, +0.6221] |
| positive_control | +0.6855 [+0.6786, +0.6927] | +0.6842 [+0.6780, +0.6914] |
| model_minus_persistence | +0.2741 [+0.2355, +0.3146] | +0.2908 [+0.2524, +0.3316] |
| model_minus_linear | +0.0444 [+0.0306, +0.0590] | +0.0714 [+0.0592, +0.0839] |
| model_minus_tree | -0.0086 [-0.0183, +0.0008] | +0.0119 [+0.0044, +0.0195] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.867; top-decile net -8.14 [-21.82, +6.03]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +55.36 | +45.36 |
| 2 | 51694 | +19.26 | +9.26 |
| 3 | 51694 | +11.16 | +1.16 |
| 4 | 51694 | +7.66 | -2.34 |
| 5 | 51694 | +5.30 | -4.70 |
| 6 | 51694 | +1.42 | -8.58 |
| 7 | 51694 | -2.82 | -12.82 |
| 8 | 51694 | +2.72 | -7.28 |
| 9 | 51694 | -3.56 | -13.56 |
| 10 | 51694 | +1.86 | -8.14 |

**late**: monotonicity -0.430; top-decile net -6.10 [-24.26, +11.00]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +12.76 | +2.76 |
| 2 | 60000 | +6.45 | -3.55 |
| 3 | 60000 | -3.32 | -13.32 |
| 4 | 60000 | -7.13 | -17.13 |
| 5 | 60000 | -13.26 | -23.26 |
| 6 | 60000 | -14.51 | -24.51 |
| 7 | 60000 | -10.02 | -20.02 |
| 8 | 60000 | -9.23 | -19.23 |
| 9 | 60000 | -7.57 | -17.57 |
| 10 | 60000 | +3.90 | -6.10 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4990 [+0.4689, +0.5276] | +0.5020 [+0.4783, +0.5271] |
| bbw_hi=True | +0.4803 [+0.4434, +0.5182] | +0.4929 [+0.4650, +0.5225] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4894 [+0.4585, +0.5168] | +0.5016 [+0.4779, +0.5265] |
| candidate=True | +0.4667 [+0.4127, +0.5235] | +0.4810 [+0.4275, +0.5346] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4866 [+0.4433, +0.5302] | +0.5033 [+0.4646, +0.5455] |
| pair=AVAX/USDT | +0.4682 [+0.4276, +0.5090] | +0.4974 [+0.4590, +0.5374] |
| pair=BCH/USDT | +0.4957 [+0.4541, +0.5353] | +0.5071 [+0.4716, +0.5427] |
| pair=DOT/USDT | +0.4755 [+0.4306, +0.5202] | +0.4984 [+0.4632, +0.5343] |
| pair=LINK/USDT | +0.4870 [+0.4444, +0.5301] | +0.4988 [+0.4615, +0.5393] |
| pair=LTC/USDT | +0.4991 [+0.4575, +0.5380] | +0.5082 [+0.4715, +0.5475] |
| pair=NEAR/USDT | +0.4775 [+0.4341, +0.5208] | +0.4997 [+0.4608, +0.5400] |
| pair=SOL/USDT | +0.4650 [+0.4219, +0.5105] | +0.4877 [+0.4501, +0.5263] |
| pair=XRP/USDT | +0.4855 [+0.4379, +0.5295] | +0.4926 [+0.4547, +0.5310] |
| pair=ZEC/USDT | +0.4928 [+0.4528, +0.5324] | +0.5005 [+0.4586, +0.5403] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4802 [+0.4382, +0.5219] | +0.4988 [+0.4661, +0.5315] |
| short_warmup=True | +0.4915 [+0.4389, +0.5403] | +0.4980 [+0.4523, +0.5414] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5082 [+0.4790, +0.5393] | +0.5060 [+0.4798, +0.5324] |
| volreg_on=True | +0.4693 [+0.4248, +0.5157] | +0.4849 [+0.4471, +0.5211] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2drs/f02 | +0.225999 | False | -0.003937 | unavailable | unavailable |
| 057_mt2drs/f03 | +0.165578 | False | -0.005230 | unavailable | unavailable |
| 057_mt2drs/f04 | +0.217268 | False | -0.009556 | unavailable | unavailable |
| 057_mt2drs/f05 | +0.212370 | False | -0.003417 | unavailable | unavailable |
| 057_mt2drs/f06 | +0.235921 | False | -0.003615 | unavailable | unavailable |
| 057_mt2drs/f07 | +0.233163 | False | -0.011287 | unavailable | unavailable |
| 057_mt2drs/f08 | +0.207519 | False | -0.003089 | unavailable | unavailable |
| 057_mt2drs/f09 | +0.249405 | False | -0.000214 | unavailable | unavailable |
| 057_mt2drs/f10 | +0.252245 | False | +0.002319 | unavailable | unavailable |
| 057_mt2drs/f11 | +0.260778 | False | -0.003073 | unavailable | unavailable |
| 057_mt2drs/f12 | +0.254128 | False | -0.004197 | unavailable | unavailable |
| 057_mt2drs/f13 | +0.256806 | False | +0.002941 | unavailable | unavailable |
| 057_mt2drs/f14 | +0.249930 | False | -0.006645 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnmt2@2
- plan sha 9b29e9842065f2b9; commit 4f837003; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

