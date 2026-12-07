# Model card: nnmt2 / NNMT2_LR_RI_TBA_BT_DIR_RSXA / plan 058_mt2drsxa

## Verdict (signal): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | no |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | yes |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 058_mt2drsxa/f02 pass (3465 bars, max diff +0.00000000), 058_mt2drsxa/f03 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f04 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f05 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f06 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f07 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f08 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f09 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f10 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f11 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f12 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f13 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['058_mt2drsxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 058_mt2drsxa/f02 0.314, 058_mt2drsxa/f03 0.326, 058_mt2drsxa/f04 0.326, 058_mt2drsxa/f05 0.326, 058_mt2drsxa/f06 0.326, 058_mt2drsxa/f07 0.326, 058_mt2drsxa/f08 0.326, 058_mt2drsxa/f09 0.326, 058_mt2drsxa/f10 0.326, 058_mt2drsxa/f11 0.326, 058_mt2drsxa/f12 0.326, 058_mt2drsxa/f13 0.326, 058_mt2drsxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5244 [+0.4962, +0.5539] | +0.5284 [+0.5043, +0.5532] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5192 [+0.4953, +0.5447] | +0.5384 [+0.5160, +0.5613] |
| tree | +0.5169 [+0.4934, +0.5411] | +0.5293 [+0.5065, +0.5520] |
| null | +0.5068 [+0.4787, +0.5346] | +0.5057 [+0.4803, +0.5306] |
| positive_control | +0.6827 [+0.6759, +0.6895] | +0.6824 [+0.6764, +0.6887] |
| model_minus_persistence | +0.0386 [-0.0088, +0.0846] | +0.0470 [+0.0076, +0.0891] |
| model_minus_linear | +0.0052 [-0.0107, +0.0215] | -0.0101 [-0.0243, +0.0041] |
| model_minus_tree | +0.0075 [-0.0090, +0.0257] | -0.0009 [-0.0184, +0.0153] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5242 [+0.4958, +0.5540] | +0.5288 [+0.5046, +0.5539] |
| persistence | +0.4854 [+0.4598, +0.5121] | +0.4808 [+0.4537, +0.5068] |
| linear | +0.5193 [+0.4952, +0.5450] | +0.5390 [+0.5163, +0.5620] |
| tree | +0.5167 [+0.4930, +0.5411] | +0.5295 [+0.5065, +0.5523] |
| null | +0.5065 [+0.4782, +0.5346] | +0.5055 [+0.4799, +0.5306] |
| positive_control | +0.6827 [+0.6759, +0.6895] | +0.6824 [+0.6764, +0.6887] |
| model_minus_persistence | +0.0388 [-0.0090, +0.0850] | +0.0480 [+0.0082, +0.0905] |
| model_minus_linear | +0.0049 [-0.0111, +0.0214] | -0.0101 [-0.0245, +0.0042] |
| model_minus_tree | +0.0075 [-0.0091, +0.0259] | -0.0006 [-0.0182, +0.0157] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.806; top-decile net +34.28 [-1.12, +66.69]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -0.67 | -10.67 |
| 2 | 51694 | +3.60 | -6.40 |
| 3 | 51694 | +5.33 | -4.67 |
| 4 | 51694 | +4.91 | -5.09 |
| 5 | 51694 | +1.94 | -8.06 |
| 6 | 51694 | +3.02 | -6.98 |
| 7 | 51694 | +5.71 | -4.29 |
| 8 | 51694 | +7.51 | -2.48 |
| 9 | 51694 | +22.74 | +12.74 |
| 10 | 51694 | +44.28 | +34.28 |

**late**: monotonicity +1.000; top-decile net +15.18 [-28.95, +58.00]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -20.91 | -30.91 |
| 2 | 60000 | -19.14 | -29.14 |
| 3 | 60000 | -16.18 | -26.18 |
| 4 | 60000 | -11.96 | -21.96 |
| 5 | 60000 | -11.33 | -21.33 |
| 6 | 60000 | -4.44 | -14.44 |
| 7 | 60001 | -2.39 | -12.39 |
| 8 | 59999 | +5.91 | -4.09 |
| 9 | 60000 | +13.31 | +3.31 |
| 10 | 60000 | +25.18 | +15.18 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5087 [+0.4829, +0.5329] | +0.5260 [+0.5031, +0.5485] |
| bbw_hi=True | +0.5332 [+0.4978, +0.5680] | +0.5312 [+0.5002, +0.5623] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5201 [+0.4929, +0.5485] | +0.5271 [+0.5039, +0.5511] |
| candidate=True | +0.5592 [+0.5064, +0.6106] | +0.5498 [+0.4923, +0.6062] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5259 [+0.4926, +0.5594] | +0.5464 [+0.5174, +0.5756] |
| pair=AVAX/USDT | +0.5094 [+0.4715, +0.5461] | +0.5190 [+0.4888, +0.5503] |
| pair=BCH/USDT | +0.5390 [+0.5037, +0.5743] | +0.5392 [+0.5070, +0.5701] |
| pair=DOT/USDT | +0.5174 [+0.4812, +0.5516] | +0.5293 [+0.4990, +0.5591] |
| pair=LINK/USDT | +0.5094 [+0.4725, +0.5464] | +0.5202 [+0.4884, +0.5517] |
| pair=LTC/USDT | +0.5270 [+0.4910, +0.5632] | +0.5335 [+0.5014, +0.5669] |
| pair=NEAR/USDT | +0.5248 [+0.4896, +0.5622] | +0.5433 [+0.5139, +0.5734] |
| pair=SOL/USDT | +0.5324 [+0.4973, +0.5694] | +0.5203 [+0.4896, +0.5520] |
| pair=XRP/USDT | +0.5377 [+0.5035, +0.5727] | +0.5230 [+0.4921, +0.5539] |
| pair=ZEC/USDT | +0.5336 [+0.5009, +0.5683] | +0.5104 [+0.4745, +0.5449] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5259 [+0.4930, +0.5596] | +0.5228 [+0.4927, +0.5523] |
| short_warmup=True | +0.5213 [+0.4694, +0.5751] | +0.5402 [+0.4958, +0.5856] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5092 [+0.4808, +0.5399] | +0.5289 [+0.5026, +0.5547] |
| volreg_on=True | +0.5324 [+0.4894, +0.5743] | +0.5316 [+0.4935, +0.5711] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 058_mt2drsxa/f02 | +0.039551 | False | +0.007426 | unavailable | unavailable |
| 058_mt2drsxa/f03 | +0.028646 | False | +0.016744 | unavailable | unavailable |
| 058_mt2drsxa/f04 | +0.023713 | False | +0.093642 | unavailable | unavailable |
| 058_mt2drsxa/f05 | +0.028227 | False | +0.059877 | unavailable | unavailable |
| 058_mt2drsxa/f06 | +0.038369 | False | +0.009116 | unavailable | unavailable |
| 058_mt2drsxa/f07 | +0.038998 | False | +0.034455 | unavailable | unavailable |
| 058_mt2drsxa/f08 | +0.042643 | False | +0.049715 | unavailable | unavailable |
| 058_mt2drsxa/f09 | +0.042082 | False | +0.058919 | unavailable | unavailable |
| 058_mt2drsxa/f10 | +0.039851 | False | +0.048825 | unavailable | unavailable |
| 058_mt2drsxa/f11 | +0.053904 | False | +0.028212 | unavailable | unavailable |
| 058_mt2drsxa/f12 | +0.061948 | False | +0.031176 | unavailable | unavailable |
| 058_mt2drsxa/f13 | +0.052517 | False | -0.049755 | unavailable | unavailable |
| 058_mt2drsxa/f14 | +0.028452 | False | +0.085060 | unavailable | unavailable |

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | yes |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 058_mt2drsxa/f02 pass (3465 bars, max diff +0.00000000), 058_mt2drsxa/f03 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f04 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f05 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f06 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f07 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f08 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f09 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f10 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f11 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f12 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f13 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['058_mt2drsxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 058_mt2drsxa/f02 0.314, 058_mt2drsxa/f03 0.326, 058_mt2drsxa/f04 0.326, 058_mt2drsxa/f05 0.326, 058_mt2drsxa/f06 0.326, 058_mt2drsxa/f07 0.326, 058_mt2drsxa/f08 0.326, 058_mt2drsxa/f09 0.326, 058_mt2drsxa/f10 0.326, 058_mt2drsxa/f11 0.326, 058_mt2drsxa/f12 0.326, 058_mt2drsxa/f13 0.326, 058_mt2drsxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5163 [+0.4859, +0.5483] | +0.5036 [+0.4777, +0.5293] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5166 [+0.4896, +0.5444] | +0.4974 [+0.4729, +0.5213] |
| tree | +0.5103 [+0.4823, +0.5388] | +0.5028 [+0.4758, +0.5291] |
| null | +0.5002 [+0.4691, +0.5322] | +0.5041 [+0.4785, +0.5286] |
| positive_control | +0.5123 [+0.5052, +0.5195] | +0.5097 [+0.5034, +0.5159] |
| model_minus_persistence | +0.0306 [-0.0116, +0.0727] | +0.0223 [-0.0182, +0.0625] |
| model_minus_linear | -0.0003 [-0.0171, +0.0176] | +0.0062 [-0.0116, +0.0231] |
| model_minus_tree | +0.0060 [-0.0126, +0.0251] | +0.0007 [-0.0220, +0.0235] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9303 [+0.9225, +0.9381] | +0.9218 [+0.9148, +0.9288] |
| persistence | +0.4970 [+0.4722, +0.5227] | +0.4756 [+0.4533, +0.4972] |
| linear | +0.9081 [+0.8995, +0.9170] | +0.9036 [+0.8963, +0.9111] |
| tree | +0.9339 [+0.9260, +0.9421] | +0.9260 [+0.9191, +0.9333] |
| null | +0.5616 [+0.5374, +0.5853] | +0.5793 [+0.5615, +0.5966] |
| positive_control | +0.7544 [+0.7508, +0.7579] | +0.7555 [+0.7524, +0.7585] |
| model_minus_persistence | +0.4333 [+0.4056, +0.4607] | +0.4462 [+0.4212, +0.4720] |
| model_minus_linear | +0.0221 [+0.0177, +0.0264] | +0.0183 [+0.0140, +0.0227] |
| model_minus_tree | -0.0037 [-0.0072, -0.0001] | -0.0042 [-0.0074, -0.0011] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.927; top-decile net +33.23 [+5.40, +61.11]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -1.89 | -11.88 |
| 2 | 51694 | -2.33 | -12.34 |
| 3 | 51694 | -1.03 | -11.03 |
| 4 | 51694 | +2.68 | -7.32 |
| 5 | 51694 | -1.47 | -11.47 |
| 6 | 51694 | -0.92 | -10.92 |
| 7 | 51694 | +8.57 | -1.43 |
| 8 | 51694 | +13.76 | +3.76 |
| 9 | 51694 | +37.77 | +27.77 |
| 10 | 51694 | +43.23 | +33.23 |

**late**: monotonicity +0.139; top-decile net +10.42 [-20.28, +40.03]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -3.09 | -13.09 |
| 2 | 60000 | -1.44 | -11.44 |
| 3 | 60000 | -3.89 | -13.89 |
| 4 | 60000 | -9.95 | -19.95 |
| 5 | 60000 | -11.15 | -21.15 |
| 6 | 60001 | -13.66 | -23.66 |
| 7 | 59999 | -14.65 | -24.65 |
| 8 | 60000 | -1.14 | -11.14 |
| 9 | 60000 | -3.40 | -13.40 |
| 10 | 60000 | +20.42 | +10.42 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5012 [+0.4559, +0.5452] | +0.5052 [+0.4664, +0.5433] |
| bbw_hi=True | +0.5157 [+0.4820, +0.5491] | +0.5067 [+0.4784, +0.5331] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5124 [+0.4833, +0.5421] | +0.5020 [+0.4769, +0.5261] |
| candidate=True | +0.4987 [+0.4593, +0.5378] | +0.4998 [+0.4724, +0.5269] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5192 [+0.4817, +0.5568] | +0.4960 [+0.4646, +0.5280] |
| pair=AVAX/USDT | +0.5237 [+0.4820, +0.5648] | +0.5061 [+0.4707, +0.5416] |
| pair=BCH/USDT | +0.5118 [+0.4752, +0.5478] | +0.5061 [+0.4734, +0.5391] |
| pair=DOT/USDT | +0.5170 [+0.4728, +0.5619] | +0.4965 [+0.4651, +0.5265] |
| pair=LINK/USDT | +0.5158 [+0.4742, +0.5586] | +0.4991 [+0.4624, +0.5341] |
| pair=LTC/USDT | +0.5053 [+0.4607, +0.5486] | +0.5087 [+0.4728, +0.5462] |
| pair=NEAR/USDT | +0.5268 [+0.4875, +0.5660] | +0.4969 [+0.4649, +0.5283] |
| pair=SOL/USDT | +0.5286 [+0.4850, +0.5733] | +0.5095 [+0.4727, +0.5461] |
| pair=XRP/USDT | +0.5162 [+0.4726, +0.5626] | +0.5071 [+0.4696, +0.5436] |
| pair=ZEC/USDT | +0.5171 [+0.4844, +0.5528] | +0.5185 [+0.4864, +0.5536] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5272 [+0.4891, +0.5644] | +0.5098 [+0.4772, +0.5413] |
| short_warmup=True | +0.4934 [+0.4405, +0.5481] | +0.4914 [+0.4447, +0.5408] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4969 [+0.4596, +0.5326] | +0.4954 [+0.4664, +0.5247] |
| volreg_on=True | +0.5277 [+0.4870, +0.5674] | +0.5180 [+0.4823, +0.5525] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 058_mt2drsxa/f02 | +0.254620 | False | +0.003282 | unavailable | unavailable |
| 058_mt2drsxa/f03 | +0.319052 | False | +0.004645 | unavailable | unavailable |
| 058_mt2drsxa/f04 | +0.352718 | False | +0.006144 | unavailable | unavailable |
| 058_mt2drsxa/f05 | +0.330144 | False | +0.002825 | unavailable | unavailable |
| 058_mt2drsxa/f06 | +0.343429 | False | +0.003603 | unavailable | unavailable |
| 058_mt2drsxa/f07 | +0.374120 | False | +0.007075 | unavailable | unavailable |
| 058_mt2drsxa/f08 | +0.381211 | False | +0.000281 | unavailable | unavailable |
| 058_mt2drsxa/f09 | +0.344284 | False | +0.001953 | unavailable | unavailable |
| 058_mt2drsxa/f10 | +0.325980 | False | -0.001725 | unavailable | unavailable |
| 058_mt2drsxa/f11 | +0.367836 | False | +0.004882 | unavailable | unavailable |
| 058_mt2drsxa/f12 | +0.348050 | False | +0.002895 | unavailable | unavailable |
| 058_mt2drsxa/f13 | +0.311842 | False | -0.002631 | unavailable | unavailable |
| 058_mt2drsxa/f14 | +0.286937 | False | +0.005015 | unavailable | unavailable |

## Verdict (vx16): **REFUSED_INSTRUMENT**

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
- replay agreement: 058_mt2drsxa/f02 pass (3465 bars, max diff +0.00000000), 058_mt2drsxa/f03 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f04 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f05 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f06 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f07 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f08 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f09 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f10 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f11 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f12 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f13 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['058_mt2drsxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 058_mt2drsxa/f02 0.314, 058_mt2drsxa/f03 0.326, 058_mt2drsxa/f04 0.326, 058_mt2drsxa/f05 0.326, 058_mt2drsxa/f06 0.326, 058_mt2drsxa/f07 0.326, 058_mt2drsxa/f08 0.326, 058_mt2drsxa/f09 0.326, 058_mt2drsxa/f10 0.326, 058_mt2drsxa/f11 0.326, 058_mt2drsxa/f12 0.326, 058_mt2drsxa/f13 0.326, 058_mt2drsxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4861 [+0.4546, +0.5158] | +0.5002 [+0.4762, +0.5241] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4844 [+0.4566, +0.5097] | +0.4887 [+0.4645, +0.5132] |
| tree | +0.4819 [+0.4518, +0.5101] | +0.4972 [+0.4746, +0.5207] |
| null | +0.4920 [+0.4642, +0.5185] | +0.4997 [+0.4756, +0.5232] |
| positive_control | +0.4996 [+0.4951, +0.5042] | +0.5001 [+0.4965, +0.5037] |
| model_minus_persistence | +0.0003 [-0.0375, +0.0374] | +0.0189 [-0.0157, +0.0538] |
| model_minus_linear | +0.0017 [-0.0143, +0.0165] | +0.0115 [-0.0004, +0.0229] |
| model_minus_tree | +0.0041 [-0.0052, +0.0134] | +0.0031 [-0.0045, +0.0109] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6991 [+0.6710, +0.7262] | +0.7144 [+0.6907, +0.7376] |
| persistence | +0.4913 [+0.4702, +0.5119] | +0.4944 [+0.4693, +0.5178] |
| linear | +0.6475 [+0.6254, +0.6690] | +0.6502 [+0.6270, +0.6717] |
| tree | +0.6976 [+0.6718, +0.7241] | +0.7006 [+0.6778, +0.7217] |
| null | +0.5470 [+0.5198, +0.5753] | +0.5858 [+0.5617, +0.6108] |
| positive_control | +0.6837 [+0.6799, +0.6879] | +0.6818 [+0.6785, +0.6853] |
| model_minus_persistence | +0.2078 [+0.1736, +0.2428] | +0.2200 [+0.1872, +0.2544] |
| model_minus_linear | +0.0516 [+0.0360, +0.0671] | +0.0642 [+0.0517, +0.0765] |
| model_minus_tree | +0.0014 [-0.0071, +0.0101] | +0.0137 [+0.0056, +0.0217] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.964; top-decile net -10.02 [-24.93, +4.90]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +50.28 | +40.28 |
| 2 | 51694 | +19.07 | +9.06 |
| 3 | 51694 | +12.56 | +2.56 |
| 4 | 51694 | +10.62 | +0.62 |
| 5 | 51694 | +5.66 | -4.34 |
| 6 | 51694 | +5.46 | -4.54 |
| 7 | 51695 | +1.08 | -8.91 |
| 8 | 51693 | -2.29 | -12.29 |
| 9 | 51694 | -4.04 | -14.04 |
| 10 | 51694 | -0.02 | -10.02 |

**late**: monotonicity -0.345; top-decile net -0.12 [-16.85, +16.86]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +14.08 | +4.08 |
| 2 | 60000 | -0.76 | -10.76 |
| 3 | 60000 | -7.88 | -17.88 |
| 4 | 60000 | -5.85 | -15.85 |
| 5 | 60000 | -10.22 | -20.22 |
| 6 | 60000 | -10.35 | -20.35 |
| 7 | 60000 | -13.26 | -23.26 |
| 8 | 60000 | -10.71 | -20.71 |
| 9 | 60000 | -6.87 | -16.87 |
| 10 | 60000 | +9.88 | -0.12 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5004 [+0.4736, +0.5272] | +0.5055 [+0.4829, +0.5276] |
| bbw_hi=True | +0.4847 [+0.4504, +0.5196] | +0.4944 [+0.4697, +0.5202] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4898 [+0.4604, +0.5168] | +0.5017 [+0.4789, +0.5245] |
| candidate=True | +0.4810 [+0.4360, +0.5301] | +0.4886 [+0.4479, +0.5313] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4904 [+0.4499, +0.5318] | +0.5062 [+0.4689, +0.5468] |
| pair=AVAX/USDT | +0.4722 [+0.4327, +0.5127] | +0.4994 [+0.4642, +0.5367] |
| pair=BCH/USDT | +0.4974 [+0.4589, +0.5343] | +0.5016 [+0.4687, +0.5345] |
| pair=DOT/USDT | +0.4794 [+0.4376, +0.5211] | +0.5001 [+0.4665, +0.5338] |
| pair=LINK/USDT | +0.4880 [+0.4489, +0.5293] | +0.4963 [+0.4610, +0.5332] |
| pair=LTC/USDT | +0.5021 [+0.4626, +0.5405] | +0.5099 [+0.4746, +0.5461] |
| pair=NEAR/USDT | +0.4804 [+0.4386, +0.5222] | +0.5043 [+0.4665, +0.5414] |
| pair=SOL/USDT | +0.4674 [+0.4245, +0.5109] | +0.4894 [+0.4550, +0.5261] |
| pair=XRP/USDT | +0.4797 [+0.4356, +0.5217] | +0.4953 [+0.4610, +0.5306] |
| pair=ZEC/USDT | +0.5007 [+0.4612, +0.5396] | +0.5073 [+0.4677, +0.5475] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4843 [+0.4457, +0.5226] | +0.4991 [+0.4697, +0.5285] |
| short_warmup=True | +0.4903 [+0.4408, +0.5395] | +0.5021 [+0.4602, +0.5424] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5111 [+0.4818, +0.5406] | +0.5072 [+0.4828, +0.5314] |
| volreg_on=True | +0.4709 [+0.4316, +0.5133] | +0.4887 [+0.4550, +0.5204] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 058_mt2drsxa/f02 | +0.168144 | False | -0.006185 | unavailable | unavailable |
| 058_mt2drsxa/f03 | +0.130163 | False | -0.007362 | unavailable | unavailable |
| 058_mt2drsxa/f04 | +0.124476 | False | -0.016628 | unavailable | unavailable |
| 058_mt2drsxa/f05 | +0.134753 | False | -0.005735 | unavailable | unavailable |
| 058_mt2drsxa/f06 | +0.140977 | False | -0.005240 | unavailable | unavailable |
| 058_mt2drsxa/f07 | +0.151435 | False | -0.016265 | unavailable | unavailable |
| 058_mt2drsxa/f08 | +0.141630 | False | -0.007943 | unavailable | unavailable |
| 058_mt2drsxa/f09 | +0.147376 | False | +0.002385 | unavailable | unavailable |
| 058_mt2drsxa/f10 | +0.186210 | False | +0.004287 | unavailable | unavailable |
| 058_mt2drsxa/f11 | +0.195841 | False | -0.001991 | unavailable | unavailable |
| 058_mt2drsxa/f12 | +0.197551 | False | -0.005125 | unavailable | unavailable |
| 058_mt2drsxa/f13 | +0.191278 | False | +0.003968 | unavailable | unavailable |
| 058_mt2drsxa/f14 | +0.187776 | False | -0.007010 | unavailable | unavailable |

## Verdict (vx192): **REFUSED_INSTRUMENT**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

Failed instrument checks: positive_control_above_chance[early], positive_control_above_chance[late]

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | no |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': False, 'late': False}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 058_mt2drsxa/f02 pass (3465 bars, max diff +0.00000000), 058_mt2drsxa/f03 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f04 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f05 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f06 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f07 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f08 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f09 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f10 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f11 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f12 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f13 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['058_mt2drsxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 058_mt2drsxa/f02 0.314, 058_mt2drsxa/f03 0.326, 058_mt2drsxa/f04 0.326, 058_mt2drsxa/f05 0.326, 058_mt2drsxa/f06 0.326, 058_mt2drsxa/f07 0.326, 058_mt2drsxa/f08 0.326, 058_mt2drsxa/f09 0.326, 058_mt2drsxa/f10 0.326, 058_mt2drsxa/f11 0.326, 058_mt2drsxa/f12 0.326, 058_mt2drsxa/f13 0.326, 058_mt2drsxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4822 [+0.4477, +0.5151] | +0.4973 [+0.4708, +0.5245] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4820 [+0.4505, +0.5115] | +0.4917 [+0.4648, +0.5188] |
| tree | +0.4825 [+0.4494, +0.5145] | +0.4971 [+0.4711, +0.5236] |
| null | +0.4894 [+0.4586, +0.5192] | +0.4982 [+0.4719, +0.5239] |
| positive_control | +0.4988 [+0.4906, +0.5068] | +0.5009 [+0.4936, +0.5081] |
| model_minus_persistence | -0.0036 [-0.0451, +0.0369] | +0.0159 [-0.0208, +0.0522] |
| model_minus_linear | +0.0002 [-0.0118, +0.0116] | +0.0055 [-0.0044, +0.0153] |
| model_minus_tree | -0.0003 [-0.0083, +0.0076] | +0.0001 [-0.0065, +0.0070] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7831 [+0.7477, +0.8183] | +0.8115 [+0.7806, +0.8422] |
| persistence | +0.4851 [+0.4627, +0.5080] | +0.5025 [+0.4755, +0.5292] |
| linear | +0.7360 [+0.7055, +0.7661] | +0.7413 [+0.7093, +0.7726] |
| tree | +0.7810 [+0.7439, +0.8165] | +0.7972 [+0.7649, +0.8296] |
| null | +0.5471 [+0.5110, +0.5818] | +0.5849 [+0.5551, +0.6157] |
| positive_control | +0.6845 [+0.6768, +0.6929] | +0.6845 [+0.6768, +0.6927] |
| model_minus_persistence | +0.2980 [+0.2566, +0.3382] | +0.3091 [+0.2708, +0.3513] |
| model_minus_linear | +0.0470 [+0.0334, +0.0606] | +0.0702 [+0.0593, +0.0815] |
| model_minus_tree | +0.0021 [-0.0074, +0.0115] | +0.0143 [+0.0065, +0.0223] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.830; top-decile net -8.88 [-23.29, +5.50]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +54.61 | +44.61 |
| 2 | 51694 | +21.41 | +11.41 |
| 3 | 51694 | +13.98 | +3.98 |
| 4 | 51694 | +10.57 | +0.57 |
| 5 | 51694 | +3.63 | -6.37 |
| 6 | 51694 | +0.77 | -9.23 |
| 7 | 51694 | -3.03 | -13.03 |
| 8 | 51694 | -2.73 | -12.73 |
| 9 | 51694 | -1.97 | -11.97 |
| 10 | 51694 | +1.12 | -8.88 |

**late**: monotonicity -0.261; top-decile net -6.32 [-23.69, +10.54]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +20.80 | +10.80 |
| 2 | 60000 | +7.06 | -2.94 |
| 3 | 60000 | -5.09 | -15.09 |
| 4 | 60000 | -12.62 | -22.61 |
| 5 | 60000 | -16.92 | -26.92 |
| 6 | 60000 | -12.15 | -22.15 |
| 7 | 60001 | -9.13 | -19.13 |
| 8 | 59999 | -9.56 | -19.57 |
| 9 | 60000 | -8.01 | -18.01 |
| 10 | 60000 | +3.68 | -6.32 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4980 [+0.4678, +0.5262] | +0.5022 [+0.4784, +0.5265] |
| bbw_hi=True | +0.4790 [+0.4410, +0.5175] | +0.4891 [+0.4596, +0.5196] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4862 [+0.4540, +0.5158] | +0.4993 [+0.4741, +0.5254] |
| candidate=True | +0.4688 [+0.4150, +0.5277] | +0.4726 [+0.4281, +0.5206] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4881 [+0.4437, +0.5320] | +0.5013 [+0.4621, +0.5430] |
| pair=AVAX/USDT | +0.4642 [+0.4216, +0.5079] | +0.4955 [+0.4566, +0.5366] |
| pair=BCH/USDT | +0.4952 [+0.4530, +0.5354] | +0.5045 [+0.4700, +0.5401] |
| pair=DOT/USDT | +0.4739 [+0.4272, +0.5195] | +0.4985 [+0.4627, +0.5354] |
| pair=LINK/USDT | +0.4874 [+0.4447, +0.5311] | +0.5006 [+0.4629, +0.5414] |
| pair=LTC/USDT | +0.5000 [+0.4571, +0.5416] | +0.5066 [+0.4697, +0.5460] |
| pair=NEAR/USDT | +0.4747 [+0.4292, +0.5194] | +0.4990 [+0.4588, +0.5407] |
| pair=SOL/USDT | +0.4637 [+0.4196, +0.5100] | +0.4865 [+0.4477, +0.5265] |
| pair=XRP/USDT | +0.4789 [+0.4295, +0.5236] | +0.4905 [+0.4522, +0.5305] |
| pair=ZEC/USDT | +0.4915 [+0.4507, +0.5305] | +0.4954 [+0.4530, +0.5373] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4782 [+0.4361, +0.5208] | +0.4977 [+0.4644, +0.5307] |
| short_warmup=True | +0.4911 [+0.4384, +0.5411] | +0.4959 [+0.4503, +0.5413] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5071 [+0.4767, +0.5374] | +0.5044 [+0.4779, +0.5300] |
| volreg_on=True | +0.4679 [+0.4243, +0.5150] | +0.4836 [+0.4455, +0.5200] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 058_mt2drsxa/f02 | +0.234894 | False | -0.003924 | unavailable | unavailable |
| 058_mt2drsxa/f03 | +0.204168 | False | -0.005650 | unavailable | unavailable |
| 058_mt2drsxa/f04 | +0.242091 | False | -0.007961 | unavailable | unavailable |
| 058_mt2drsxa/f05 | +0.240409 | False | -0.002977 | unavailable | unavailable |
| 058_mt2drsxa/f06 | +0.253141 | False | -0.003365 | unavailable | unavailable |
| 058_mt2drsxa/f07 | +0.266193 | False | -0.010817 | unavailable | unavailable |
| 058_mt2drsxa/f08 | +0.245300 | False | -0.003520 | unavailable | unavailable |
| 058_mt2drsxa/f09 | +0.260158 | False | -0.000441 | unavailable | unavailable |
| 058_mt2drsxa/f10 | +0.263524 | False | +0.002037 | unavailable | unavailable |
| 058_mt2drsxa/f11 | +0.269480 | False | -0.003732 | unavailable | unavailable |
| 058_mt2drsxa/f12 | +0.268520 | False | -0.003817 | unavailable | unavailable |
| 058_mt2drsxa/f13 | +0.270635 | False | +0.001986 | unavailable | unavailable |
| 058_mt2drsxa/f14 | +0.258940 | False | -0.006363 | unavailable | unavailable |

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
- replay agreement: 058_mt2drsxa/f02 pass (3465 bars, max diff +0.00000000), 058_mt2drsxa/f03 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f04 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f05 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f06 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f07 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f08 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f09 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f10 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f11 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f12 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f13 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['058_mt2drsxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 058_mt2drsxa/f02 0.314, 058_mt2drsxa/f03 0.326, 058_mt2drsxa/f04 0.326, 058_mt2drsxa/f05 0.326, 058_mt2drsxa/f06 0.326, 058_mt2drsxa/f07 0.326, 058_mt2drsxa/f08 0.326, 058_mt2drsxa/f09 0.326, 058_mt2drsxa/f10 0.326, 058_mt2drsxa/f11 0.326, 058_mt2drsxa/f12 0.326, 058_mt2drsxa/f13 0.326, 058_mt2drsxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4830 [+0.4495, +0.5142] | +0.4985 [+0.4743, +0.5232] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4838 [+0.4556, +0.5107] | +0.4910 [+0.4665, +0.5153] |
| tree | +0.4833 [+0.4530, +0.5127] | +0.4970 [+0.4738, +0.5206] |
| null | +0.4893 [+0.4594, +0.5174] | +0.4985 [+0.4741, +0.5230] |
| positive_control | +0.4997 [+0.4934, +0.5061] | +0.5011 [+0.4962, +0.5064] |
| model_minus_persistence | -0.0028 [-0.0429, +0.0366] | +0.0172 [-0.0177, +0.0523] |
| model_minus_linear | -0.0009 [-0.0157, +0.0134] | +0.0075 [-0.0029, +0.0178] |
| model_minus_tree | -0.0003 [-0.0095, +0.0090] | +0.0016 [-0.0049, +0.0085] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7462 [+0.7138, +0.7778] | +0.7831 [+0.7557, +0.8104] |
| persistence | +0.4905 [+0.4688, +0.5130] | +0.5006 [+0.4732, +0.5260] |
| linear | +0.6967 [+0.6726, +0.7207] | +0.7144 [+0.6878, +0.7396] |
| tree | +0.7487 [+0.7192, +0.7785] | +0.7707 [+0.7449, +0.7964] |
| null | +0.5602 [+0.5292, +0.5917] | +0.6085 [+0.5814, +0.6365] |
| positive_control | +0.6853 [+0.6799, +0.6912] | +0.6836 [+0.6788, +0.6889] |
| model_minus_persistence | +0.2556 [+0.2187, +0.2938] | +0.2824 [+0.2465, +0.3207] |
| model_minus_linear | +0.0495 [+0.0345, +0.0647] | +0.0687 [+0.0577, +0.0798] |
| model_minus_tree | -0.0026 [-0.0110, +0.0057] | +0.0123 [+0.0055, +0.0192] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.879; top-decile net -8.49 [-23.06, +6.45]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +58.40 | +48.40 |
| 2 | 51694 | +17.97 | +7.97 |
| 3 | 51694 | +10.18 | +0.18 |
| 4 | 51694 | +9.45 | -0.55 |
| 5 | 51694 | +5.98 | -4.02 |
| 6 | 51694 | +0.04 | -9.96 |
| 7 | 51694 | -1.25 | -11.25 |
| 8 | 51694 | -1.45 | -11.45 |
| 9 | 51694 | -2.46 | -12.46 |
| 10 | 51694 | +1.51 | -8.49 |

**late**: monotonicity -0.430; top-decile net -5.00 [-22.72, +11.53]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +14.16 | +4.16 |
| 2 | 60000 | +1.10 | -8.90 |
| 3 | 60000 | -5.68 | -15.69 |
| 4 | 60000 | -6.32 | -16.32 |
| 5 | 60000 | -8.89 | -18.89 |
| 6 | 60000 | -10.88 | -20.88 |
| 7 | 60000 | -12.62 | -22.62 |
| 8 | 60000 | -11.17 | -21.17 |
| 9 | 60000 | -6.64 | -16.64 |
| 10 | 60000 | +5.00 | -5.00 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4978 [+0.4692, +0.5261] | +0.5024 [+0.4816, +0.5244] |
| bbw_hi=True | +0.4804 [+0.4450, +0.5169] | +0.4926 [+0.4664, +0.5201] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4869 [+0.4560, +0.5152] | +0.5004 [+0.4772, +0.5239] |
| candidate=True | +0.4682 [+0.4171, +0.5213] | +0.4793 [+0.4348, +0.5259] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4848 [+0.4423, +0.5276] | +0.5048 [+0.4672, +0.5451] |
| pair=AVAX/USDT | +0.4705 [+0.4300, +0.5134] | +0.4972 [+0.4605, +0.5356] |
| pair=BCH/USDT | +0.4935 [+0.4533, +0.5305] | +0.5059 [+0.4731, +0.5389] |
| pair=DOT/USDT | +0.4780 [+0.4337, +0.5217] | +0.4995 [+0.4655, +0.5337] |
| pair=LINK/USDT | +0.4848 [+0.4435, +0.5277] | +0.4961 [+0.4599, +0.5353] |
| pair=LTC/USDT | +0.4997 [+0.4575, +0.5394] | +0.5058 [+0.4704, +0.5435] |
| pair=NEAR/USDT | +0.4749 [+0.4316, +0.5180] | +0.4982 [+0.4597, +0.5358] |
| pair=SOL/USDT | +0.4634 [+0.4196, +0.5082] | +0.4894 [+0.4542, +0.5270] |
| pair=XRP/USDT | +0.4784 [+0.4303, +0.5218] | +0.4930 [+0.4571, +0.5298] |
| pair=ZEC/USDT | +0.4990 [+0.4596, +0.5383] | +0.5021 [+0.4604, +0.5425] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4797 [+0.4396, +0.5203] | +0.4980 [+0.4672, +0.5284] |
| short_warmup=True | +0.4901 [+0.4400, +0.5381] | +0.4993 [+0.4560, +0.5406] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5077 [+0.4779, +0.5379] | +0.5056 [+0.4805, +0.5296] |
| volreg_on=True | +0.4681 [+0.4256, +0.5127] | +0.4857 [+0.4506, +0.5189] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 058_mt2drsxa/f02 | +0.210555 | False | -0.004729 | unavailable | unavailable |
| 058_mt2drsxa/f03 | +0.178648 | False | -0.005182 | unavailable | unavailable |
| 058_mt2drsxa/f04 | +0.156879 | False | -0.012121 | unavailable | unavailable |
| 058_mt2drsxa/f05 | +0.214158 | False | -0.003339 | unavailable | unavailable |
| 058_mt2drsxa/f06 | +0.227896 | False | -0.003189 | unavailable | unavailable |
| 058_mt2drsxa/f07 | +0.239647 | False | -0.012174 | unavailable | unavailable |
| 058_mt2drsxa/f08 | +0.219624 | False | -0.003485 | unavailable | unavailable |
| 058_mt2drsxa/f09 | +0.235503 | False | +0.000689 | unavailable | unavailable |
| 058_mt2drsxa/f10 | +0.233711 | False | +0.002459 | unavailable | unavailable |
| 058_mt2drsxa/f11 | +0.241006 | False | -0.002870 | unavailable | unavailable |
| 058_mt2drsxa/f12 | +0.244683 | False | -0.003667 | unavailable | unavailable |
| 058_mt2drsxa/f13 | +0.242664 | False | +0.002740 | unavailable | unavailable |
| 058_mt2drsxa/f14 | +0.232529 | False | -0.005919 | unavailable | unavailable |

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
- replay agreement: 058_mt2drsxa/f02 pass (3465 bars, max diff +0.00000000), 058_mt2drsxa/f03 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f04 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f05 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f06 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f07 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f08 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f09 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f10 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f11 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f12 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f13 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['058_mt2drsxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 058_mt2drsxa/f02 0.314, 058_mt2drsxa/f03 0.326, 058_mt2drsxa/f04 0.326, 058_mt2drsxa/f05 0.326, 058_mt2drsxa/f06 0.326, 058_mt2drsxa/f07 0.326, 058_mt2drsxa/f08 0.326, 058_mt2drsxa/f09 0.326, 058_mt2drsxa/f10 0.326, 058_mt2drsxa/f11 0.326, 058_mt2drsxa/f12 0.326, 058_mt2drsxa/f13 0.326, 058_mt2drsxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4903 [+0.4599, +0.5181] | +0.5027 [+0.4792, +0.5263] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4853 [+0.4583, +0.5099] | +0.4862 [+0.4626, +0.5101] |
| tree | +0.4816 [+0.4512, +0.5101] | +0.4967 [+0.4741, +0.5194] |
| null | +0.4949 [+0.4681, +0.5201] | +0.5014 [+0.4777, +0.5243] |
| positive_control | +0.4997 [+0.4960, +0.5033] | +0.5004 [+0.4974, +0.5034] |
| model_minus_persistence | +0.0045 [-0.0322, +0.0395] | +0.0214 [-0.0124, +0.0556] |
| model_minus_linear | +0.0050 [-0.0079, +0.0180] | +0.0165 [+0.0059, +0.0269] |
| model_minus_tree | +0.0087 [-0.0045, +0.0209] | +0.0060 [-0.0016, +0.0145] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6514 [+0.6283, +0.6741] | +0.6543 [+0.6339, +0.6744] |
| persistence | +0.4957 [+0.4751, +0.5165] | +0.4956 [+0.4720, +0.5180] |
| linear | +0.6094 [+0.5892, +0.6290] | +0.5997 [+0.5795, +0.6185] |
| tree | +0.6516 [+0.6271, +0.6766] | +0.6467 [+0.6267, +0.6645] |
| null | +0.5287 [+0.5034, +0.5534] | +0.5530 [+0.5315, +0.5754] |
| positive_control | +0.6841 [+0.6809, +0.6873] | +0.6824 [+0.6797, +0.6851] |
| model_minus_persistence | +0.1557 [+0.1263, +0.1862] | +0.1586 [+0.1303, +0.1891] |
| model_minus_linear | +0.0420 [+0.0302, +0.0539] | +0.0546 [+0.0442, +0.0645] |
| model_minus_tree | -0.0003 [-0.0125, +0.0109] | +0.0076 [-0.0003, +0.0157] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.976; top-decile net -12.04 [-26.95, +3.45]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +43.78 | +33.78 |
| 2 | 51694 | +19.13 | +9.13 |
| 3 | 51694 | +13.61 | +3.61 |
| 4 | 51695 | +11.98 | +1.98 |
| 5 | 51693 | +5.48 | -4.52 |
| 6 | 51694 | +6.05 | -3.95 |
| 7 | 51694 | +2.79 | -7.21 |
| 8 | 51694 | -1.79 | -11.79 |
| 9 | 51694 | -0.63 | -10.63 |
| 10 | 51694 | -2.04 | -12.04 |

**late**: monotonicity -0.091; top-decile net -4.51 [-21.62, +12.80]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +12.46 | +2.46 |
| 2 | 60000 | -5.68 | -15.68 |
| 3 | 60000 | -5.83 | -15.83 |
| 4 | 60000 | -9.23 | -19.23 |
| 5 | 60000 | -8.47 | -18.48 |
| 6 | 60000 | -9.86 | -19.86 |
| 7 | 60000 | -10.49 | -20.49 |
| 8 | 60000 | -7.52 | -17.52 |
| 9 | 60000 | -2.81 | -12.81 |
| 10 | 60000 | +5.49 | -4.51 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5084 [+0.4821, +0.5335] | +0.5084 [+0.4879, +0.5300] |
| bbw_hi=True | +0.4886 [+0.4564, +0.5217] | +0.4962 [+0.4704, +0.5217] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4936 [+0.4653, +0.5200] | +0.5040 [+0.4817, +0.5262] |
| candidate=True | +0.4972 [+0.4514, +0.5449] | +0.4962 [+0.4586, +0.5361] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4902 [+0.4508, +0.5290] | +0.5088 [+0.4744, +0.5464] |
| pair=AVAX/USDT | +0.4814 [+0.4436, +0.5202] | +0.5018 [+0.4681, +0.5364] |
| pair=BCH/USDT | +0.5009 [+0.4630, +0.5381] | +0.5044 [+0.4743, +0.5351] |
| pair=DOT/USDT | +0.4849 [+0.4456, +0.5262] | +0.5027 [+0.4713, +0.5354] |
| pair=LINK/USDT | +0.4912 [+0.4517, +0.5315] | +0.4975 [+0.4638, +0.5332] |
| pair=LTC/USDT | +0.5097 [+0.4699, +0.5471] | +0.5095 [+0.4757, +0.5447] |
| pair=NEAR/USDT | +0.4835 [+0.4447, +0.5233] | +0.5096 [+0.4732, +0.5459] |
| pair=SOL/USDT | +0.4726 [+0.4320, +0.5148] | +0.4900 [+0.4555, +0.5256] |
| pair=XRP/USDT | +0.4803 [+0.4380, +0.5220] | +0.4971 [+0.4633, +0.5334] |
| pair=ZEC/USDT | +0.5016 [+0.4634, +0.5386] | +0.5094 [+0.4701, +0.5485] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4884 [+0.4527, +0.5234] | +0.5017 [+0.4721, +0.5313] |
| short_warmup=True | +0.4945 [+0.4438, +0.5444] | +0.5043 [+0.4636, +0.5433] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5158 [+0.4870, +0.5430] | +0.5091 [+0.4857, +0.5336] |
| volreg_on=True | +0.4740 [+0.4342, +0.5149] | +0.4912 [+0.4573, +0.5249] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 058_mt2drsxa/f02 | +0.091295 | False | -0.012720 | unavailable | unavailable |
| 058_mt2drsxa/f03 | +0.097986 | False | -0.007652 | unavailable | unavailable |
| 058_mt2drsxa/f04 | +0.093985 | False | -0.018721 | unavailable | unavailable |
| 058_mt2drsxa/f05 | +0.100559 | False | -0.007655 | unavailable | unavailable |
| 058_mt2drsxa/f06 | +0.110188 | False | -0.009132 | unavailable | unavailable |
| 058_mt2drsxa/f07 | +0.120904 | False | -0.017540 | unavailable | unavailable |
| 058_mt2drsxa/f08 | +0.112709 | False | -0.011040 | unavailable | unavailable |
| 058_mt2drsxa/f09 | +0.110326 | False | +0.001569 | unavailable | unavailable |
| 058_mt2drsxa/f10 | +0.112309 | False | +0.010547 | unavailable | unavailable |
| 058_mt2drsxa/f11 | +0.119472 | False | -0.002641 | unavailable | unavailable |
| 058_mt2drsxa/f12 | +0.113321 | False | -0.008279 | unavailable | unavailable |
| 058_mt2drsxa/f13 | +0.110626 | False | +0.009483 | unavailable | unavailable |
| 058_mt2drsxa/f14 | +0.137886 | False | -0.009908 | unavailable | unavailable |

## Verdict (vx96): **REFUSED_INSTRUMENT**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

Failed instrument checks: positive_control_above_chance[early], positive_control_above_chance[late]

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | no |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': False, 'late': False}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 058_mt2drsxa/f02 pass (3465 bars, max diff +0.00000000), 058_mt2drsxa/f03 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f04 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f05 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f06 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f07 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f08 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f09 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f10 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f11 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f12 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f13 pass (3850 bars, max diff +0.00000000), 058_mt2drsxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['058_mt2drsxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 058_mt2drsxa/f02 0.314, 058_mt2drsxa/f03 0.326, 058_mt2drsxa/f04 0.326, 058_mt2drsxa/f05 0.326, 058_mt2drsxa/f06 0.326, 058_mt2drsxa/f07 0.326, 058_mt2drsxa/f08 0.326, 058_mt2drsxa/f09 0.326, 058_mt2drsxa/f10 0.326, 058_mt2drsxa/f11 0.326, 058_mt2drsxa/f12 0.326, 058_mt2drsxa/f13 0.326, 058_mt2drsxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4831 [+0.4489, +0.5150] | +0.4984 [+0.4730, +0.5247] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4826 [+0.4532, +0.5102] | +0.4913 [+0.4654, +0.5176] |
| tree | +0.4825 [+0.4501, +0.5131] | +0.4971 [+0.4727, +0.5219] |
| null | +0.4884 [+0.4577, +0.5171] | +0.4976 [+0.4727, +0.5224] |
| positive_control | +0.4999 [+0.4926, +0.5073] | +0.5005 [+0.4946, +0.5067] |
| model_minus_persistence | -0.0027 [-0.0434, +0.0373] | +0.0170 [-0.0189, +0.0527] |
| model_minus_linear | +0.0005 [-0.0128, +0.0133] | +0.0071 [-0.0032, +0.0170] |
| model_minus_tree | +0.0006 [-0.0074, +0.0086] | +0.0013 [-0.0053, +0.0085] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7601 [+0.7268, +0.7939] | +0.7932 [+0.7641, +0.8234] |
| persistence | +0.4778 [+0.4557, +0.5010] | +0.4998 [+0.4728, +0.5264] |
| linear | +0.7094 [+0.6828, +0.7361] | +0.7225 [+0.6936, +0.7515] |
| tree | +0.7602 [+0.7269, +0.7936] | +0.7807 [+0.7533, +0.8100] |
| null | +0.5507 [+0.5177, +0.5839] | +0.5924 [+0.5634, +0.6224] |
| positive_control | +0.6855 [+0.6786, +0.6927] | +0.6842 [+0.6780, +0.6914] |
| model_minus_persistence | +0.2823 [+0.2434, +0.3228] | +0.2934 [+0.2540, +0.3342] |
| model_minus_linear | +0.0506 [+0.0347, +0.0653] | +0.0708 [+0.0598, +0.0822] |
| model_minus_tree | -0.0001 [-0.0087, +0.0083] | +0.0125 [+0.0049, +0.0201] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.830; top-decile net -8.61 [-23.06, +6.35]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +58.33 | +48.33 |
| 2 | 51694 | +20.29 | +10.29 |
| 3 | 51694 | +7.98 | -2.02 |
| 4 | 51694 | +6.69 | -3.31 |
| 5 | 51694 | +6.94 | -3.06 |
| 6 | 51694 | +0.14 | -9.87 |
| 7 | 51694 | -4.05 | -14.05 |
| 8 | 51694 | +1.44 | -8.56 |
| 9 | 51694 | -0.78 | -10.78 |
| 10 | 51694 | +1.40 | -8.61 |

**late**: monotonicity -0.297; top-decile net -5.43 [-22.81, +11.19]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +18.82 | +8.82 |
| 2 | 60000 | +2.42 | -7.58 |
| 3 | 60000 | -3.76 | -13.76 |
| 4 | 60000 | -9.72 | -19.72 |
| 5 | 60000 | -13.61 | -23.61 |
| 6 | 60000 | -11.03 | -21.02 |
| 7 | 60000 | -10.37 | -20.37 |
| 8 | 60000 | -11.67 | -21.67 |
| 9 | 60000 | -7.60 | -17.60 |
| 10 | 60000 | +4.57 | -5.43 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4989 [+0.4690, +0.5272] | +0.5024 [+0.4802, +0.5255] |
| bbw_hi=True | +0.4791 [+0.4409, +0.5169] | +0.4913 [+0.4634, +0.5205] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4874 [+0.4549, +0.5168] | +0.5004 [+0.4767, +0.5252] |
| candidate=True | +0.4637 [+0.4124, +0.5186] | +0.4761 [+0.4298, +0.5252] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4859 [+0.4424, +0.5304] | +0.5035 [+0.4657, +0.5450] |
| pair=AVAX/USDT | +0.4679 [+0.4258, +0.5093] | +0.4977 [+0.4598, +0.5372] |
| pair=BCH/USDT | +0.4971 [+0.4556, +0.5353] | +0.5064 [+0.4725, +0.5405] |
| pair=DOT/USDT | +0.4779 [+0.4317, +0.5227] | +0.4980 [+0.4643, +0.5337] |
| pair=LINK/USDT | +0.4842 [+0.4408, +0.5272] | +0.4993 [+0.4617, +0.5392] |
| pair=LTC/USDT | +0.4983 [+0.4554, +0.5391] | +0.5095 [+0.4728, +0.5469] |
| pair=NEAR/USDT | +0.4755 [+0.4312, +0.5195] | +0.4986 [+0.4597, +0.5381] |
| pair=SOL/USDT | +0.4648 [+0.4210, +0.5108] | +0.4888 [+0.4511, +0.5282] |
| pair=XRP/USDT | +0.4852 [+0.4369, +0.5290] | +0.4920 [+0.4546, +0.5305] |
| pair=ZEC/USDT | +0.4922 [+0.4521, +0.5312] | +0.4988 [+0.4570, +0.5400] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4799 [+0.4383, +0.5215] | +0.4982 [+0.4654, +0.5301] |
| short_warmup=True | +0.4900 [+0.4385, +0.5393] | +0.4983 [+0.4543, +0.5414] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5067 [+0.4767, +0.5369] | +0.5058 [+0.4806, +0.5306] |
| volreg_on=True | +0.4699 [+0.4259, +0.5160] | +0.4844 [+0.4467, +0.5192] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 058_mt2drsxa/f02 | +0.226012 | False | -0.003937 | unavailable | unavailable |
| 058_mt2drsxa/f03 | +0.188200 | False | -0.005644 | unavailable | unavailable |
| 058_mt2drsxa/f04 | +0.217486 | False | -0.009544 | unavailable | unavailable |
| 058_mt2drsxa/f05 | +0.224066 | False | -0.003359 | unavailable | unavailable |
| 058_mt2drsxa/f06 | +0.235488 | False | -0.002666 | unavailable | unavailable |
| 058_mt2drsxa/f07 | +0.250701 | False | -0.010772 | unavailable | unavailable |
| 058_mt2drsxa/f08 | +0.228880 | False | -0.004374 | unavailable | unavailable |
| 058_mt2drsxa/f09 | +0.244733 | False | -0.000377 | unavailable | unavailable |
| 058_mt2drsxa/f10 | +0.245915 | False | +0.002654 | unavailable | unavailable |
| 058_mt2drsxa/f11 | +0.253548 | False | -0.003168 | unavailable | unavailable |
| 058_mt2drsxa/f12 | +0.257450 | False | -0.004145 | unavailable | unavailable |
| 058_mt2drsxa/f13 | +0.256734 | False | +0.002649 | unavailable | unavailable |
| 058_mt2drsxa/f14 | +0.246225 | False | -0.006692 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnmt2@2
- plan sha 49a4b7d74ef32eb5; commit ff9dac2a; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

