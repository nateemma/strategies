# Model card: nnmt2 / NNMT2_LR_RI_TBA_BT / plan 041_mt2b

## Verdict (signal): **MODEL_FAIL**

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
- replay agreement: 041_mt2b/f02 pass (3465 bars, max diff +0.00000000), 041_mt2b/f03 pass (3850 bars, max diff +0.00000000), 041_mt2b/f04 pass (3850 bars, max diff +0.00000000), 041_mt2b/f05 pass (3850 bars, max diff +0.00000000), 041_mt2b/f06 pass (3850 bars, max diff +0.00000000), 041_mt2b/f07 pass (3850 bars, max diff +0.00000000), 041_mt2b/f08 pass (3850 bars, max diff +0.00000000), 041_mt2b/f09 pass (3850 bars, max diff +0.00000000), 041_mt2b/f10 pass (3850 bars, max diff +0.00000000), 041_mt2b/f11 pass (3850 bars, max diff +0.00000000), 041_mt2b/f12 pass (3850 bars, max diff +0.00000000), 041_mt2b/f13 pass (3850 bars, max diff +0.00000000), 041_mt2b/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2b/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2b/f02 0.314, 041_mt2b/f03 0.326, 041_mt2b/f04 0.326, 041_mt2b/f05 0.326, 041_mt2b/f06 0.326, 041_mt2b/f07 0.326, 041_mt2b/f08 0.326, 041_mt2b/f09 0.326, 041_mt2b/f10 0.326, 041_mt2b/f11 0.326, 041_mt2b/f12 0.326, 041_mt2b/f13 0.326, 041_mt2b/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4907 [+0.4614, +0.5200] | +0.5068 [+0.4854, +0.5278] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5046 [+0.4883, +0.5207] | +0.5072 [+0.4924, +0.5213] |
| tree | +0.5014 [+0.4824, +0.5207] | +0.5160 [+0.4998, +0.5316] |
| null | +0.4960 [+0.4689, +0.5212] | +0.4991 [+0.4783, +0.5203] |
| positive_control | +0.5821 [+0.5761, +0.5884] | +0.5802 [+0.5752, +0.5855] |
| model_minus_persistence | +0.0050 [-0.0325, +0.0406] | +0.0255 [-0.0083, +0.0593] |
| model_minus_linear | -0.0139 [-0.0326, +0.0048] | -0.0004 [-0.0132, +0.0122] |
| model_minus_tree | -0.0107 [-0.0245, +0.0029] | -0.0092 [-0.0199, +0.0014] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5816 [+0.5580, +0.6035] | +0.5920 [+0.5742, +0.6094] |
| persistence | +0.4859 [+0.4665, +0.5066] | +0.4779 [+0.4548, +0.4997] |
| linear | +0.5591 [+0.5458, +0.5720] | +0.5591 [+0.5461, +0.5711] |
| tree | +0.5780 [+0.5624, +0.5944] | +0.5871 [+0.5730, +0.6011] |
| null | +0.5133 [+0.4898, +0.5347] | +0.5278 [+0.5104, +0.5465] |
| positive_control | +0.6856 [+0.6813, +0.6903] | +0.6839 [+0.6800, +0.6879] |
| model_minus_persistence | +0.0956 [+0.0628, +0.1266] | +0.1140 [+0.0830, +0.1449] |
| model_minus_linear | +0.0224 [+0.0076, +0.0374] | +0.0329 [+0.0218, +0.0440] |
| model_minus_tree | +0.0036 [-0.0076, +0.0142] | +0.0049 [-0.0044, +0.0136] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.455; top-decile net +4.41 [-12.55, +20.64]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +49.22 | +39.22 |
| 2 | 51694 | +24.41 | +14.41 |
| 3 | 51694 | +14.10 | +4.10 |
| 4 | 51694 | +3.73 | -6.27 |
| 5 | 51694 | -1.07 | -11.07 |
| 6 | 51694 | -4.26 | -14.26 |
| 7 | 51694 | -2.60 | -12.60 |
| 8 | 51694 | -0.13 | -10.13 |
| 9 | 51694 | +0.57 | -9.43 |
| 10 | 51694 | +14.41 | +4.41 |

**late**: monotonicity +0.018; top-decile net +14.37 [-2.66, +31.55]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +7.54 | -2.46 |
| 2 | 60000 | +3.13 | -6.87 |
| 3 | 60000 | -6.81 | -16.81 |
| 4 | 60000 | -10.19 | -20.19 |
| 5 | 60000 | -16.51 | -26.51 |
| 6 | 60000 | -15.77 | -25.77 |
| 7 | 60000 | -14.23 | -24.23 |
| 8 | 60000 | -6.66 | -16.66 |
| 9 | 60000 | -6.81 | -16.81 |
| 10 | 60000 | +24.36 | +14.37 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5098 [+0.4865, +0.5313] | +0.5089 [+0.4919, +0.5266] |
| bbw_hi=True | +0.4839 [+0.4516, +0.5187] | +0.5024 [+0.4795, +0.5258] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4937 [+0.4655, +0.5203] | +0.5085 [+0.4888, +0.5285] |
| candidate=True | +0.4629 [+0.3873, +0.5412] | +0.5071 [+0.4409, +0.5770] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4994 [+0.4608, +0.5387] | +0.5246 [+0.4930, +0.5580] |
| pair=AVAX/USDT | +0.4747 [+0.4357, +0.5147] | +0.4924 [+0.4600, +0.5258] |
| pair=BCH/USDT | +0.5028 [+0.4657, +0.5379] | +0.5241 [+0.4974, +0.5514] |
| pair=DOT/USDT | +0.4848 [+0.4461, +0.5240] | +0.5132 [+0.4846, +0.5416] |
| pair=LINK/USDT | +0.4862 [+0.4471, +0.5252] | +0.4984 [+0.4651, +0.5342] |
| pair=LTC/USDT | +0.5036 [+0.4657, +0.5401] | +0.5125 [+0.4793, +0.5456] |
| pair=NEAR/USDT | +0.4855 [+0.4467, +0.5233] | +0.5242 [+0.4898, +0.5576] |
| pair=SOL/USDT | +0.4657 [+0.4259, +0.5061] | +0.4852 [+0.4515, +0.5194] |
| pair=XRP/USDT | +0.4926 [+0.4505, +0.5330] | +0.4934 [+0.4611, +0.5276] |
| pair=ZEC/USDT | +0.5206 [+0.4861, +0.5555] | +0.5168 [+0.4785, +0.5541] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4909 [+0.4543, +0.5265] | +0.5067 [+0.4805, +0.5324] |
| short_warmup=True | +0.4906 [+0.4462, +0.5337] | +0.5066 [+0.4711, +0.5410] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5172 [+0.4918, +0.5421] | +0.5151 [+0.4950, +0.5348] |
| volreg_on=True | +0.4734 [+0.4350, +0.5136] | +0.4943 [+0.4634, +0.5244] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2b/f02 | +0.073183 | False | -0.012901 | unavailable | unavailable |
| 041_mt2b/f03 | +0.082984 | False | -0.008787 | unavailable | unavailable |
| 041_mt2b/f04 | +0.084602 | False | -0.018812 | unavailable | unavailable |
| 041_mt2b/f05 | +0.079647 | False | -0.010521 | unavailable | unavailable |
| 041_mt2b/f06 | +0.083102 | False | -0.006393 | unavailable | unavailable |
| 041_mt2b/f07 | +0.088580 | False | -0.026968 | unavailable | unavailable |
| 041_mt2b/f08 | +0.090621 | False | -0.021277 | unavailable | unavailable |
| 041_mt2b/f09 | +0.090833 | False | +0.016646 | unavailable | unavailable |
| 041_mt2b/f10 | +0.087258 | False | +0.012476 | unavailable | unavailable |
| 041_mt2b/f11 | +0.097933 | False | -0.001467 | unavailable | unavailable |
| 041_mt2b/f12 | +0.093305 | False | -0.001879 | unavailable | unavailable |
| 041_mt2b/f13 | +0.085518 | False | +0.017673 | unavailable | unavailable |
| 041_mt2b/f14 | +0.088681 | False | -0.010791 | unavailable | unavailable |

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
- replay agreement: 041_mt2b/f02 pass (3465 bars, max diff +0.00000000), 041_mt2b/f03 pass (3850 bars, max diff +0.00000000), 041_mt2b/f04 pass (3850 bars, max diff +0.00000000), 041_mt2b/f05 pass (3850 bars, max diff +0.00000000), 041_mt2b/f06 pass (3850 bars, max diff +0.00000000), 041_mt2b/f07 pass (3850 bars, max diff +0.00000000), 041_mt2b/f08 pass (3850 bars, max diff +0.00000000), 041_mt2b/f09 pass (3850 bars, max diff +0.00000000), 041_mt2b/f10 pass (3850 bars, max diff +0.00000000), 041_mt2b/f11 pass (3850 bars, max diff +0.00000000), 041_mt2b/f12 pass (3850 bars, max diff +0.00000000), 041_mt2b/f13 pass (3850 bars, max diff +0.00000000), 041_mt2b/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2b/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2b/f02 0.314, 041_mt2b/f03 0.326, 041_mt2b/f04 0.326, 041_mt2b/f05 0.326, 041_mt2b/f06 0.326, 041_mt2b/f07 0.326, 041_mt2b/f08 0.326, 041_mt2b/f09 0.326, 041_mt2b/f10 0.326, 041_mt2b/f11 0.326, 041_mt2b/f12 0.326, 041_mt2b/f13 0.326, 041_mt2b/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5008 [+0.4672, +0.5360] | +0.5063 [+0.4785, +0.5339] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5163 [+0.4894, +0.5444] | +0.4974 [+0.4735, +0.5214] |
| tree | +0.5135 [+0.4850, +0.5410] | +0.5057 [+0.4803, +0.5317] |
| null | +0.4872 [+0.4543, +0.5169] | +0.5013 [+0.4742, +0.5295] |
| positive_control | +0.5123 [+0.5052, +0.5195] | +0.5097 [+0.5034, +0.5159] |
| model_minus_persistence | +0.0150 [-0.0310, +0.0615] | +0.0250 [-0.0162, +0.0664] |
| model_minus_linear | -0.0155 [-0.0407, +0.0096] | +0.0089 [-0.0128, +0.0316] |
| model_minus_tree | -0.0128 [-0.0498, +0.0232] | +0.0006 [-0.0285, +0.0294] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9348 [+0.9261, +0.9440] | +0.9264 [+0.9184, +0.9348] |
| persistence | +0.4970 [+0.4722, +0.5227] | +0.4756 [+0.4533, +0.4972] |
| linear | +0.9154 [+0.9071, +0.9238] | +0.9092 [+0.9023, +0.9165] |
| tree | +0.9343 [+0.9266, +0.9423] | +0.9263 [+0.9196, +0.9334] |
| null | +0.5521 [+0.5297, +0.5747] | +0.5706 [+0.5512, +0.5883] |
| positive_control | +0.7544 [+0.7508, +0.7579] | +0.7555 [+0.7524, +0.7585] |
| model_minus_persistence | +0.4379 [+0.4102, +0.4657] | +0.4508 [+0.4249, +0.4775] |
| model_minus_linear | +0.0194 [+0.0150, +0.0242] | +0.0172 [+0.0127, +0.0216] |
| model_minus_tree | +0.0006 [-0.0028, +0.0041] | +0.0001 [-0.0026, +0.0027] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.600; top-decile net +54.37 [+25.55, +84.03]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +6.21 | -3.79 |
| 2 | 51694 | +0.35 | -9.65 |
| 3 | 51694 | +1.64 | -8.36 |
| 4 | 51694 | -3.32 | -13.32 |
| 5 | 51694 | -3.21 | -13.21 |
| 6 | 51694 | -4.88 | -14.88 |
| 7 | 51694 | +8.56 | -1.44 |
| 8 | 51694 | +10.35 | +0.35 |
| 9 | 51694 | +18.30 | +8.30 |
| 10 | 51694 | +64.36 | +54.37 |

**late**: monotonicity -0.054; top-decile net +24.10 [-12.99, +61.60]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -6.56 | -16.56 |
| 2 | 60000 | -2.14 | -12.14 |
| 3 | 60000 | -3.00 | -13.00 |
| 4 | 60001 | -9.61 | -19.61 |
| 5 | 59999 | -12.11 | -22.11 |
| 6 | 60000 | -14.29 | -24.29 |
| 7 | 60000 | -12.80 | -22.80 |
| 8 | 60000 | -11.91 | -21.91 |
| 9 | 60000 | -3.61 | -13.61 |
| 10 | 60000 | +34.10 | +24.10 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4666 [+0.4181, +0.5135] | +0.5150 [+0.4723, +0.5605] |
| bbw_hi=True | +0.5132 [+0.4782, +0.5494] | +0.5074 [+0.4781, +0.5358] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4957 [+0.4633, +0.5287] | +0.5034 [+0.4756, +0.5305] |
| candidate=True | +0.5028 [+0.4684, +0.5335] | +0.5159 [+0.4607, +0.5684] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5059 [+0.4606, +0.5489] | +0.4912 [+0.4571, +0.5236] |
| pair=AVAX/USDT | +0.5033 [+0.4634, +0.5429] | +0.5142 [+0.4791, +0.5481] |
| pair=BCH/USDT | +0.4979 [+0.4555, +0.5409] | +0.5062 [+0.4727, +0.5399] |
| pair=DOT/USDT | +0.4927 [+0.4492, +0.5358] | +0.5033 [+0.4691, +0.5361] |
| pair=LINK/USDT | +0.5052 [+0.4660, +0.5449] | +0.5006 [+0.4635, +0.5375] |
| pair=LTC/USDT | +0.4888 [+0.4411, +0.5331] | +0.5068 [+0.4684, +0.5462] |
| pair=NEAR/USDT | +0.5066 [+0.4667, +0.5467] | +0.5025 [+0.4685, +0.5351] |
| pair=SOL/USDT | +0.5129 [+0.4738, +0.5515] | +0.5181 [+0.4802, +0.5563] |
| pair=XRP/USDT | +0.5029 [+0.4533, +0.5514] | +0.5100 [+0.4699, +0.5515] |
| pair=ZEC/USDT | +0.5146 [+0.4781, +0.5525] | +0.5212 [+0.4845, +0.5599] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4996 [+0.4590, +0.5408] | +0.5076 [+0.4752, +0.5414] |
| short_warmup=True | +0.5031 [+0.4424, +0.5619] | +0.5043 [+0.4568, +0.5525] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4732 [+0.4333, +0.5143] | +0.5015 [+0.4673, +0.5355] |
| volreg_on=True | +0.5221 [+0.4777, +0.5658] | +0.5165 [+0.4800, +0.5538] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2b/f02 | +0.256174 | False | +0.003099 | unavailable | unavailable |
| 041_mt2b/f03 | +0.319849 | False | +0.004773 | unavailable | unavailable |
| 041_mt2b/f04 | +0.352824 | False | +0.005539 | unavailable | unavailable |
| 041_mt2b/f05 | +0.328022 | False | +0.003186 | unavailable | unavailable |
| 041_mt2b/f06 | +0.343215 | False | +0.003740 | unavailable | unavailable |
| 041_mt2b/f07 | +0.374989 | False | +0.007143 | unavailable | unavailable |
| 041_mt2b/f08 | +0.379906 | False | +0.000574 | unavailable | unavailable |
| 041_mt2b/f09 | +0.335051 | False | +0.002413 | unavailable | unavailable |
| 041_mt2b/f10 | +0.323211 | False | -0.001558 | unavailable | unavailable |
| 041_mt2b/f11 | +0.366307 | False | +0.005292 | unavailable | unavailable |
| 041_mt2b/f12 | +0.346675 | False | +0.002901 | unavailable | unavailable |
| 041_mt2b/f13 | +0.311779 | False | -0.002711 | unavailable | unavailable |
| 041_mt2b/f14 | +0.280067 | False | +0.004878 | unavailable | unavailable |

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
- replay agreement: 041_mt2b/f02 pass (3465 bars, max diff +0.00000000), 041_mt2b/f03 pass (3850 bars, max diff +0.00000000), 041_mt2b/f04 pass (3850 bars, max diff +0.00000000), 041_mt2b/f05 pass (3850 bars, max diff +0.00000000), 041_mt2b/f06 pass (3850 bars, max diff +0.00000000), 041_mt2b/f07 pass (3850 bars, max diff +0.00000000), 041_mt2b/f08 pass (3850 bars, max diff +0.00000000), 041_mt2b/f09 pass (3850 bars, max diff +0.00000000), 041_mt2b/f10 pass (3850 bars, max diff +0.00000000), 041_mt2b/f11 pass (3850 bars, max diff +0.00000000), 041_mt2b/f12 pass (3850 bars, max diff +0.00000000), 041_mt2b/f13 pass (3850 bars, max diff +0.00000000), 041_mt2b/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2b/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2b/f02 0.314, 041_mt2b/f03 0.326, 041_mt2b/f04 0.326, 041_mt2b/f05 0.326, 041_mt2b/f06 0.326, 041_mt2b/f07 0.326, 041_mt2b/f08 0.326, 041_mt2b/f09 0.326, 041_mt2b/f10 0.326, 041_mt2b/f11 0.326, 041_mt2b/f12 0.326, 041_mt2b/f13 0.326, 041_mt2b/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4852 [+0.4544, +0.5161] | +0.4994 [+0.4765, +0.5227] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4882 [+0.4634, +0.5115] | +0.4931 [+0.4720, +0.5141] |
| tree | +0.4840 [+0.4564, +0.5109] | +0.4991 [+0.4783, +0.5203] |
| null | +0.4899 [+0.4609, +0.5179] | +0.4983 [+0.4752, +0.5207] |
| positive_control | +0.4996 [+0.4951, +0.5042] | +0.5001 [+0.4965, +0.5037] |
| model_minus_persistence | -0.0005 [-0.0399, +0.0376] | +0.0180 [-0.0158, +0.0520] |
| model_minus_linear | -0.0030 [-0.0192, +0.0123] | +0.0062 [-0.0051, +0.0177] |
| model_minus_tree | +0.0012 [-0.0068, +0.0087] | +0.0003 [-0.0068, +0.0077] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7133 [+0.6844, +0.7408] | +0.7221 [+0.6988, +0.7446] |
| persistence | +0.4913 [+0.4702, +0.5119] | +0.4944 [+0.4693, +0.5178] |
| linear | +0.6459 [+0.6258, +0.6657] | +0.6460 [+0.6260, +0.6641] |
| tree | +0.6978 [+0.6731, +0.7224] | +0.6985 [+0.6774, +0.7181] |
| null | +0.5606 [+0.5320, +0.5899] | +0.5943 [+0.5712, +0.6180] |
| positive_control | +0.6837 [+0.6799, +0.6879] | +0.6818 [+0.6785, +0.6853] |
| model_minus_persistence | +0.2220 [+0.1873, +0.2580] | +0.2277 [+0.1958, +0.2608] |
| model_minus_linear | +0.0673 [+0.0513, +0.0838] | +0.0761 [+0.0646, +0.0879] |
| model_minus_tree | +0.0154 [+0.0083, +0.0223] | +0.0236 [+0.0162, +0.0315] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.879; top-decile net -5.72 [-20.90, +9.21]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +52.23 | +42.23 |
| 2 | 51694 | +22.16 | +12.16 |
| 3 | 51694 | +9.06 | -0.94 |
| 4 | 51694 | +7.11 | -2.89 |
| 5 | 51695 | +6.21 | -3.79 |
| 6 | 51693 | +2.90 | -7.10 |
| 7 | 51694 | -0.85 | -10.85 |
| 8 | 51694 | -1.91 | -11.91 |
| 9 | 51695 | -2.83 | -12.83 |
| 10 | 51693 | +4.28 | -5.72 |

**late**: monotonicity -0.418; top-decile net -1.86 [-19.20, +14.51]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +11.64 | +1.64 |
| 2 | 60000 | -2.96 | -12.96 |
| 3 | 60000 | -4.64 | -14.64 |
| 4 | 60000 | -8.29 | -18.29 |
| 5 | 60000 | -5.00 | -14.99 |
| 6 | 60000 | -8.63 | -18.63 |
| 7 | 60000 | -9.59 | -19.59 |
| 8 | 60000 | -15.45 | -25.45 |
| 9 | 60000 | -7.16 | -17.16 |
| 10 | 60000 | +8.14 | -1.86 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5001 [+0.4708, +0.5285] | +0.5031 [+0.4813, +0.5250] |
| bbw_hi=True | +0.4818 [+0.4471, +0.5180] | +0.4953 [+0.4713, +0.5193] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4883 [+0.4580, +0.5175] | +0.5010 [+0.4792, +0.5231] |
| candidate=True | +0.4628 [+0.3923, +0.5335] | +0.5107 [+0.4482, +0.5767] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4886 [+0.4477, +0.5293] | +0.5039 [+0.4662, +0.5435] |
| pair=AVAX/USDT | +0.4698 [+0.4277, +0.5128] | +0.4982 [+0.4615, +0.5360] |
| pair=BCH/USDT | +0.4953 [+0.4554, +0.5327] | +0.5017 [+0.4697, +0.5347] |
| pair=DOT/USDT | +0.4826 [+0.4388, +0.5262] | +0.4995 [+0.4662, +0.5334] |
| pair=LINK/USDT | +0.4871 [+0.4466, +0.5286] | +0.4980 [+0.4625, +0.5358] |
| pair=LTC/USDT | +0.5008 [+0.4592, +0.5410] | +0.5088 [+0.4735, +0.5448] |
| pair=NEAR/USDT | +0.4825 [+0.4383, +0.5259] | +0.5031 [+0.4656, +0.5408] |
| pair=SOL/USDT | +0.4634 [+0.4214, +0.5062] | +0.4878 [+0.4534, +0.5224] |
| pair=XRP/USDT | +0.4799 [+0.4351, +0.5228] | +0.4930 [+0.4601, +0.5262] |
| pair=ZEC/USDT | +0.5056 [+0.4680, +0.5427] | +0.5075 [+0.4670, +0.5477] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4833 [+0.4429, +0.5231] | +0.4981 [+0.4698, +0.5265] |
| short_warmup=True | +0.4895 [+0.4413, +0.5363] | +0.5014 [+0.4610, +0.5397] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5092 [+0.4788, +0.5397] | +0.5055 [+0.4821, +0.5289] |
| volreg_on=True | +0.4710 [+0.4305, +0.5141] | +0.4891 [+0.4564, +0.5201] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2b/f02 | +0.173271 | False | -0.006375 | unavailable | unavailable |
| 041_mt2b/f03 | +0.157756 | False | -0.007278 | unavailable | unavailable |
| 041_mt2b/f04 | +0.153871 | False | -0.008923 | unavailable | unavailable |
| 041_mt2b/f05 | +0.143760 | False | -0.005343 | unavailable | unavailable |
| 041_mt2b/f06 | +0.146718 | False | -0.005127 | unavailable | unavailable |
| 041_mt2b/f07 | +0.153759 | False | -0.016060 | unavailable | unavailable |
| 041_mt2b/f08 | +0.152694 | False | -0.009499 | unavailable | unavailable |
| 041_mt2b/f09 | +0.155609 | False | +0.003686 | unavailable | unavailable |
| 041_mt2b/f10 | +0.193812 | False | +0.004318 | unavailable | unavailable |
| 041_mt2b/f11 | +0.208980 | False | -0.001194 | unavailable | unavailable |
| 041_mt2b/f12 | +0.198245 | False | -0.005037 | unavailable | unavailable |
| 041_mt2b/f13 | +0.195364 | False | +0.004348 | unavailable | unavailable |
| 041_mt2b/f14 | +0.196360 | False | -0.005768 | unavailable | unavailable |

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
- replay agreement: 041_mt2b/f02 pass (3465 bars, max diff +0.00000000), 041_mt2b/f03 pass (3850 bars, max diff +0.00000000), 041_mt2b/f04 pass (3850 bars, max diff +0.00000000), 041_mt2b/f05 pass (3850 bars, max diff +0.00000000), 041_mt2b/f06 pass (3850 bars, max diff +0.00000000), 041_mt2b/f07 pass (3850 bars, max diff +0.00000000), 041_mt2b/f08 pass (3850 bars, max diff +0.00000000), 041_mt2b/f09 pass (3850 bars, max diff +0.00000000), 041_mt2b/f10 pass (3850 bars, max diff +0.00000000), 041_mt2b/f11 pass (3850 bars, max diff +0.00000000), 041_mt2b/f12 pass (3850 bars, max diff +0.00000000), 041_mt2b/f13 pass (3850 bars, max diff +0.00000000), 041_mt2b/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2b/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2b/f02 0.314, 041_mt2b/f03 0.326, 041_mt2b/f04 0.326, 041_mt2b/f05 0.326, 041_mt2b/f06 0.326, 041_mt2b/f07 0.326, 041_mt2b/f08 0.326, 041_mt2b/f09 0.326, 041_mt2b/f10 0.326, 041_mt2b/f11 0.326, 041_mt2b/f12 0.326, 041_mt2b/f13 0.326, 041_mt2b/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4833 [+0.4491, +0.5159] | +0.4957 [+0.4704, +0.5223] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4864 [+0.4596, +0.5125] | +0.4955 [+0.4719, +0.5195] |
| tree | +0.4841 [+0.4520, +0.5142] | +0.4995 [+0.4757, +0.5240] |
| null | +0.4902 [+0.4586, +0.5204] | +0.4981 [+0.4722, +0.5232] |
| positive_control | +0.4988 [+0.4906, +0.5068] | +0.5009 [+0.4936, +0.5081] |
| model_minus_persistence | -0.0025 [-0.0441, +0.0378] | +0.0144 [-0.0216, +0.0497] |
| model_minus_linear | -0.0031 [-0.0144, +0.0077] | +0.0001 [-0.0089, +0.0095] |
| model_minus_tree | -0.0008 [-0.0072, +0.0057] | -0.0038 [-0.0103, +0.0028] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7898 [+0.7543, +0.8246] | +0.8200 [+0.7896, +0.8501] |
| persistence | +0.4851 [+0.4627, +0.5080] | +0.5025 [+0.4755, +0.5292] |
| linear | +0.7305 [+0.7041, +0.7573] | +0.7361 [+0.7096, +0.7624] |
| tree | +0.7782 [+0.7450, +0.8103] | +0.7924 [+0.7651, +0.8206] |
| null | +0.5526 [+0.5175, +0.5869] | +0.5917 [+0.5621, +0.6220] |
| positive_control | +0.6845 [+0.6768, +0.6929] | +0.6845 [+0.6768, +0.6927] |
| model_minus_persistence | +0.3047 [+0.2641, +0.3463] | +0.3175 [+0.2802, +0.3599] |
| model_minus_linear | +0.0594 [+0.0462, +0.0736] | +0.0838 [+0.0729, +0.0950] |
| model_minus_tree | +0.0116 [+0.0045, +0.0186] | +0.0276 [+0.0195, +0.0352] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.709; top-decile net -6.80 [-21.28, +8.12]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +60.37 | +50.37 |
| 2 | 51694 | +18.02 | +8.03 |
| 3 | 51694 | +10.69 | +0.69 |
| 4 | 51694 | +9.87 | -0.14 |
| 5 | 51694 | +2.84 | -7.16 |
| 6 | 51694 | -2.78 | -12.78 |
| 7 | 51694 | -2.11 | -12.11 |
| 8 | 51694 | -2.54 | -12.54 |
| 9 | 51694 | +0.82 | -9.18 |
| 10 | 51694 | +3.20 | -6.80 |

**late**: monotonicity -0.273; top-decile net -10.07 [-27.18, +6.80]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +21.30 | +11.30 |
| 2 | 60000 | +8.95 | -1.05 |
| 3 | 60000 | -5.82 | -15.82 |
| 4 | 60000 | -11.86 | -21.86 |
| 5 | 60000 | -13.69 | -23.69 |
| 6 | 60000 | -11.87 | -21.87 |
| 7 | 60000 | -10.75 | -20.75 |
| 8 | 60000 | -10.74 | -20.74 |
| 9 | 60000 | -7.41 | -17.41 |
| 10 | 60000 | -0.07 | -10.07 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4992 [+0.4694, +0.5273] | +0.5002 [+0.4777, +0.5238] |
| bbw_hi=True | +0.4794 [+0.4416, +0.5180] | +0.4883 [+0.4614, +0.5175] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4867 [+0.4536, +0.5177] | +0.4981 [+0.4739, +0.5237] |
| candidate=True | +0.4552 [+0.3744, +0.5352] | +0.4973 [+0.4265, +0.5686] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4880 [+0.4432, +0.5316] | +0.5018 [+0.4629, +0.5433] |
| pair=AVAX/USDT | +0.4663 [+0.4226, +0.5106] | +0.4944 [+0.4550, +0.5351] |
| pair=BCH/USDT | +0.4951 [+0.4517, +0.5344] | +0.5000 [+0.4661, +0.5347] |
| pair=DOT/USDT | +0.4797 [+0.4341, +0.5252] | +0.4985 [+0.4634, +0.5350] |
| pair=LINK/USDT | +0.4838 [+0.4404, +0.5270] | +0.5000 [+0.4616, +0.5411] |
| pair=LTC/USDT | +0.5018 [+0.4580, +0.5437] | +0.5059 [+0.4686, +0.5441] |
| pair=NEAR/USDT | +0.4779 [+0.4315, +0.5237] | +0.4989 [+0.4588, +0.5387] |
| pair=SOL/USDT | +0.4659 [+0.4211, +0.5112] | +0.4852 [+0.4464, +0.5257] |
| pair=XRP/USDT | +0.4793 [+0.4301, +0.5245] | +0.4871 [+0.4496, +0.5262] |
| pair=ZEC/USDT | +0.4953 [+0.4554, +0.5341] | +0.4900 [+0.4475, +0.5320] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4801 [+0.4378, +0.5226] | +0.4961 [+0.4635, +0.5290] |
| short_warmup=True | +0.4907 [+0.4397, +0.5406] | +0.4942 [+0.4506, +0.5389] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5079 [+0.4767, +0.5391] | +0.5018 [+0.4756, +0.5276] |
| volreg_on=True | +0.4686 [+0.4236, +0.5148] | +0.4834 [+0.4477, +0.5185] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2b/f02 | +0.236371 | False | -0.003821 | unavailable | unavailable |
| 041_mt2b/f03 | +0.227887 | False | -0.005886 | unavailable | unavailable |
| 041_mt2b/f04 | +0.266394 | False | -0.004410 | unavailable | unavailable |
| 041_mt2b/f05 | +0.254407 | False | -0.003317 | unavailable | unavailable |
| 041_mt2b/f06 | +0.255812 | False | -0.003278 | unavailable | unavailable |
| 041_mt2b/f07 | +0.266059 | False | -0.010660 | unavailable | unavailable |
| 041_mt2b/f08 | +0.258126 | False | -0.005118 | unavailable | unavailable |
| 041_mt2b/f09 | +0.267489 | False | -0.001019 | unavailable | unavailable |
| 041_mt2b/f10 | +0.269807 | False | +0.001923 | unavailable | unavailable |
| 041_mt2b/f11 | +0.282248 | False | -0.003915 | unavailable | unavailable |
| 041_mt2b/f12 | +0.272937 | False | -0.003694 | unavailable | unavailable |
| 041_mt2b/f13 | +0.270018 | False | +0.001970 | unavailable | unavailable |
| 041_mt2b/f14 | +0.269128 | False | -0.005740 | unavailable | unavailable |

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
- replay agreement: 041_mt2b/f02 pass (3465 bars, max diff +0.00000000), 041_mt2b/f03 pass (3850 bars, max diff +0.00000000), 041_mt2b/f04 pass (3850 bars, max diff +0.00000000), 041_mt2b/f05 pass (3850 bars, max diff +0.00000000), 041_mt2b/f06 pass (3850 bars, max diff +0.00000000), 041_mt2b/f07 pass (3850 bars, max diff +0.00000000), 041_mt2b/f08 pass (3850 bars, max diff +0.00000000), 041_mt2b/f09 pass (3850 bars, max diff +0.00000000), 041_mt2b/f10 pass (3850 bars, max diff +0.00000000), 041_mt2b/f11 pass (3850 bars, max diff +0.00000000), 041_mt2b/f12 pass (3850 bars, max diff +0.00000000), 041_mt2b/f13 pass (3850 bars, max diff +0.00000000), 041_mt2b/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2b/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2b/f02 0.314, 041_mt2b/f03 0.326, 041_mt2b/f04 0.326, 041_mt2b/f05 0.326, 041_mt2b/f06 0.326, 041_mt2b/f07 0.326, 041_mt2b/f08 0.326, 041_mt2b/f09 0.326, 041_mt2b/f10 0.326, 041_mt2b/f11 0.326, 041_mt2b/f12 0.326, 041_mt2b/f13 0.326, 041_mt2b/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4825 [+0.4491, +0.5145] | +0.4977 [+0.4740, +0.5218] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4872 [+0.4617, +0.5119] | +0.4946 [+0.4732, +0.5164] |
| tree | +0.4848 [+0.4561, +0.5120] | +0.4985 [+0.4772, +0.5206] |
| null | +0.4883 [+0.4577, +0.5180] | +0.4974 [+0.4738, +0.5207] |
| positive_control | +0.4997 [+0.4934, +0.5061] | +0.5011 [+0.4962, +0.5064] |
| model_minus_persistence | -0.0032 [-0.0442, +0.0363] | +0.0164 [-0.0184, +0.0506] |
| model_minus_linear | -0.0047 [-0.0185, +0.0092] | +0.0031 [-0.0076, +0.0139] |
| model_minus_tree | -0.0022 [-0.0102, +0.0052] | -0.0008 [-0.0073, +0.0060] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7578 [+0.7253, +0.7892] | +0.7909 [+0.7643, +0.8174] |
| persistence | +0.4905 [+0.4688, +0.5130] | +0.5006 [+0.4732, +0.5260] |
| linear | +0.6946 [+0.6721, +0.7168] | +0.7115 [+0.6879, +0.7337] |
| tree | +0.7488 [+0.7210, +0.7769] | +0.7683 [+0.7437, +0.7919] |
| null | +0.5694 [+0.5378, +0.6015] | +0.6168 [+0.5903, +0.6436] |
| positive_control | +0.6853 [+0.6799, +0.6912] | +0.6836 [+0.6788, +0.6889] |
| model_minus_persistence | +0.2672 [+0.2291, +0.3061] | +0.2902 [+0.2547, +0.3279] |
| model_minus_linear | +0.0632 [+0.0484, +0.0789] | +0.0794 [+0.0676, +0.0915] |
| model_minus_tree | +0.0089 [+0.0015, +0.0161] | +0.0226 [+0.0150, +0.0298] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.636; top-decile net -4.90 [-19.49, +10.57]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +60.97 | +50.97 |
| 2 | 51694 | +24.87 | +14.87 |
| 3 | 51694 | +7.09 | -2.91 |
| 4 | 51694 | +5.02 | -4.98 |
| 5 | 51694 | +1.81 | -8.19 |
| 6 | 51694 | -2.25 | -12.25 |
| 7 | 51694 | -2.44 | -12.44 |
| 8 | 51694 | -1.08 | -11.08 |
| 9 | 51694 | -0.71 | -10.71 |
| 10 | 51694 | +5.10 | -4.90 |

**late**: monotonicity -0.370; top-decile net -8.29 [-25.52, +8.38]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +9.93 | -0.07 |
| 2 | 60000 | +7.10 | -2.90 |
| 3 | 60000 | -6.96 | -16.96 |
| 4 | 60000 | -7.90 | -17.90 |
| 5 | 60000 | -6.22 | -16.22 |
| 6 | 60000 | -11.13 | -21.13 |
| 7 | 60000 | -12.14 | -22.14 |
| 8 | 60000 | -12.85 | -22.85 |
| 9 | 60000 | -3.48 | -13.47 |
| 10 | 60000 | +1.71 | -8.29 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4982 [+0.4691, +0.5263] | +0.5010 [+0.4805, +0.5223] |
| bbw_hi=True | +0.4783 [+0.4418, +0.5153] | +0.4928 [+0.4674, +0.5195] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4859 [+0.4538, +0.5159] | +0.4998 [+0.4776, +0.5230] |
| candidate=True | +0.4469 [+0.3603, +0.5302] | +0.5019 [+0.4328, +0.5740] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4856 [+0.4436, +0.5273] | +0.5025 [+0.4643, +0.5423] |
| pair=AVAX/USDT | +0.4677 [+0.4256, +0.5121] | +0.4959 [+0.4581, +0.5343] |
| pair=BCH/USDT | +0.4928 [+0.4505, +0.5303] | +0.5025 [+0.4699, +0.5353] |
| pair=DOT/USDT | +0.4800 [+0.4364, +0.5244] | +0.4990 [+0.4646, +0.5337] |
| pair=LINK/USDT | +0.4807 [+0.4383, +0.5237] | +0.4973 [+0.4597, +0.5365] |
| pair=LTC/USDT | +0.4999 [+0.4567, +0.5420] | +0.5062 [+0.4712, +0.5428] |
| pair=NEAR/USDT | +0.4777 [+0.4325, +0.5222] | +0.4978 [+0.4589, +0.5351] |
| pair=SOL/USDT | +0.4626 [+0.4198, +0.5074] | +0.4862 [+0.4504, +0.5237] |
| pair=XRP/USDT | +0.4785 [+0.4303, +0.5235] | +0.4909 [+0.4551, +0.5277] |
| pair=ZEC/USDT | +0.5016 [+0.4653, +0.5393] | +0.5028 [+0.4613, +0.5432] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4795 [+0.4381, +0.5217] | +0.4979 [+0.4679, +0.5277] |
| short_warmup=True | +0.4892 [+0.4398, +0.5370] | +0.4969 [+0.4553, +0.5379] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5073 [+0.4762, +0.5378] | +0.5042 [+0.4801, +0.5277] |
| volreg_on=True | +0.4665 [+0.4214, +0.5119] | +0.4858 [+0.4519, +0.5182] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2b/f02 | +0.208468 | False | -0.004648 | unavailable | unavailable |
| 041_mt2b/f03 | +0.194913 | False | -0.005802 | unavailable | unavailable |
| 041_mt2b/f04 | +0.182484 | False | -0.008177 | unavailable | unavailable |
| 041_mt2b/f05 | +0.227353 | False | -0.003612 | unavailable | unavailable |
| 041_mt2b/f06 | +0.234509 | False | -0.003102 | unavailable | unavailable |
| 041_mt2b/f07 | +0.242486 | False | -0.011330 | unavailable | unavailable |
| 041_mt2b/f08 | +0.232948 | False | -0.005086 | unavailable | unavailable |
| 041_mt2b/f09 | +0.241430 | False | +0.001666 | unavailable | unavailable |
| 041_mt2b/f10 | +0.241878 | False | +0.002219 | unavailable | unavailable |
| 041_mt2b/f11 | +0.252330 | False | -0.002033 | unavailable | unavailable |
| 041_mt2b/f12 | +0.248682 | False | -0.003415 | unavailable | unavailable |
| 041_mt2b/f13 | +0.248417 | False | +0.002838 | unavailable | unavailable |
| 041_mt2b/f14 | +0.249115 | False | -0.005570 | unavailable | unavailable |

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
- replay agreement: 041_mt2b/f02 pass (3465 bars, max diff +0.00000000), 041_mt2b/f03 pass (3850 bars, max diff +0.00000000), 041_mt2b/f04 pass (3850 bars, max diff +0.00000000), 041_mt2b/f05 pass (3850 bars, max diff +0.00000000), 041_mt2b/f06 pass (3850 bars, max diff +0.00000000), 041_mt2b/f07 pass (3850 bars, max diff +0.00000000), 041_mt2b/f08 pass (3850 bars, max diff +0.00000000), 041_mt2b/f09 pass (3850 bars, max diff +0.00000000), 041_mt2b/f10 pass (3850 bars, max diff +0.00000000), 041_mt2b/f11 pass (3850 bars, max diff +0.00000000), 041_mt2b/f12 pass (3850 bars, max diff +0.00000000), 041_mt2b/f13 pass (3850 bars, max diff +0.00000000), 041_mt2b/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2b/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2b/f02 0.314, 041_mt2b/f03 0.326, 041_mt2b/f04 0.326, 041_mt2b/f05 0.326, 041_mt2b/f06 0.326, 041_mt2b/f07 0.326, 041_mt2b/f08 0.326, 041_mt2b/f09 0.326, 041_mt2b/f10 0.326, 041_mt2b/f11 0.326, 041_mt2b/f12 0.326, 041_mt2b/f13 0.326, 041_mt2b/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4904 [+0.4605, +0.5185] | +0.5000 [+0.4777, +0.5226] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4895 [+0.4646, +0.5128] | +0.4914 [+0.4701, +0.5121] |
| tree | +0.4845 [+0.4572, +0.5112] | +0.4999 [+0.4795, +0.5203] |
| null | +0.4928 [+0.4667, +0.5180] | +0.4999 [+0.4778, +0.5213] |
| positive_control | +0.4997 [+0.4960, +0.5033] | +0.5004 [+0.4974, +0.5034] |
| model_minus_persistence | +0.0046 [-0.0330, +0.0395] | +0.0187 [-0.0133, +0.0516] |
| model_minus_linear | +0.0009 [-0.0130, +0.0136] | +0.0086 [-0.0026, +0.0199] |
| model_minus_tree | +0.0059 [-0.0036, +0.0153] | +0.0002 [-0.0074, +0.0088] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6703 [+0.6465, +0.6932] | +0.6640 [+0.6449, +0.6828] |
| persistence | +0.4957 [+0.4751, +0.5165] | +0.4956 [+0.4720, +0.5180] |
| linear | +0.6067 [+0.5881, +0.6256] | +0.5951 [+0.5772, +0.6117] |
| tree | +0.6536 [+0.6309, +0.6765] | +0.6449 [+0.6268, +0.6613] |
| null | +0.5440 [+0.5185, +0.5686] | +0.5622 [+0.5427, +0.5831] |
| positive_control | +0.6841 [+0.6809, +0.6873] | +0.6824 [+0.6797, +0.6851] |
| model_minus_persistence | +0.1746 [+0.1442, +0.2055] | +0.1684 [+0.1409, +0.1969] |
| model_minus_linear | +0.0636 [+0.0517, +0.0753] | +0.0689 [+0.0590, +0.0791] |
| model_minus_tree | +0.0167 [+0.0075, +0.0253] | +0.0192 [+0.0118, +0.0267] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.794; top-decile net -5.66 [-21.11, +9.67]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +44.17 | +34.17 |
| 2 | 51694 | +22.00 | +12.00 |
| 3 | 51694 | +12.53 | +2.53 |
| 4 | 51694 | +8.47 | -1.53 |
| 5 | 51694 | +3.80 | -6.20 |
| 6 | 51694 | +2.80 | -7.20 |
| 7 | 51694 | +3.43 | -6.57 |
| 8 | 51694 | -2.83 | -12.83 |
| 9 | 51694 | -0.33 | -10.33 |
| 10 | 51694 | +4.34 | -5.66 |

**late**: monotonicity -0.188; top-decile net -11.59 [-28.27, +4.22]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +10.36 | +0.36 |
| 2 | 60000 | -2.06 | -12.06 |
| 3 | 60000 | -4.04 | -14.04 |
| 4 | 60000 | -9.87 | -19.87 |
| 5 | 60000 | -6.30 | -16.30 |
| 6 | 60000 | -8.04 | -18.04 |
| 7 | 60000 | -10.02 | -20.02 |
| 8 | 60000 | -7.49 | -17.49 |
| 9 | 60000 | -2.90 | -12.90 |
| 10 | 60000 | -1.59 | -11.59 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5084 [+0.4819, +0.5336] | +0.5044 [+0.4838, +0.5248] |
| bbw_hi=True | +0.4860 [+0.4545, +0.5185] | +0.4952 [+0.4723, +0.5189] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4928 [+0.4642, +0.5195] | +0.5013 [+0.4804, +0.5230] |
| candidate=True | +0.4909 [+0.4260, +0.5558] | +0.5127 [+0.4557, +0.5746] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4931 [+0.4535, +0.5311] | +0.5014 [+0.4680, +0.5358] |
| pair=AVAX/USDT | +0.4788 [+0.4398, +0.5187] | +0.5000 [+0.4656, +0.5355] |
| pair=BCH/USDT | +0.4998 [+0.4615, +0.5363] | +0.5021 [+0.4732, +0.5325] |
| pair=DOT/USDT | +0.4861 [+0.4449, +0.5278] | +0.5009 [+0.4691, +0.5327] |
| pair=LINK/USDT | +0.4887 [+0.4499, +0.5278] | +0.4999 [+0.4648, +0.5376] |
| pair=LTC/USDT | +0.5078 [+0.4669, +0.5467] | +0.5099 [+0.4759, +0.5454] |
| pair=NEAR/USDT | +0.4931 [+0.4529, +0.5336] | +0.5038 [+0.4689, +0.5386] |
| pair=SOL/USDT | +0.4668 [+0.4261, +0.5073] | +0.4893 [+0.4557, +0.5227] |
| pair=XRP/USDT | +0.4842 [+0.4399, +0.5244] | +0.4953 [+0.4628, +0.5287] |
| pair=ZEC/USDT | +0.5081 [+0.4725, +0.5426] | +0.5047 [+0.4682, +0.5420] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4894 [+0.4517, +0.5248] | +0.4996 [+0.4717, +0.5273] |
| short_warmup=True | +0.4929 [+0.4454, +0.5389] | +0.5004 [+0.4617, +0.5365] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5156 [+0.4883, +0.5447] | +0.5060 [+0.4832, +0.5292] |
| volreg_on=True | +0.4737 [+0.4359, +0.5139] | +0.4894 [+0.4588, +0.5195] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2b/f02 | +0.101573 | False | -0.010169 | unavailable | unavailable |
| 041_mt2b/f03 | +0.128383 | False | -0.008535 | unavailable | unavailable |
| 041_mt2b/f04 | +0.123967 | False | -0.010552 | unavailable | unavailable |
| 041_mt2b/f05 | +0.116206 | False | -0.006792 | unavailable | unavailable |
| 041_mt2b/f06 | +0.116047 | False | -0.008138 | unavailable | unavailable |
| 041_mt2b/f07 | +0.121455 | False | -0.016063 | unavailable | unavailable |
| 041_mt2b/f08 | +0.125261 | False | -0.012155 | unavailable | unavailable |
| 041_mt2b/f09 | +0.120593 | False | -0.002011 | unavailable | unavailable |
| 041_mt2b/f10 | +0.115720 | False | +0.008654 | unavailable | unavailable |
| 041_mt2b/f11 | +0.121970 | False | -0.002021 | unavailable | unavailable |
| 041_mt2b/f12 | +0.115594 | False | -0.008679 | unavailable | unavailable |
| 041_mt2b/f13 | +0.115352 | False | +0.009482 | unavailable | unavailable |
| 041_mt2b/f14 | +0.154248 | False | -0.008149 | unavailable | unavailable |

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
- replay agreement: 041_mt2b/f02 pass (3465 bars, max diff +0.00000000), 041_mt2b/f03 pass (3850 bars, max diff +0.00000000), 041_mt2b/f04 pass (3850 bars, max diff +0.00000000), 041_mt2b/f05 pass (3850 bars, max diff +0.00000000), 041_mt2b/f06 pass (3850 bars, max diff +0.00000000), 041_mt2b/f07 pass (3850 bars, max diff +0.00000000), 041_mt2b/f08 pass (3850 bars, max diff +0.00000000), 041_mt2b/f09 pass (3850 bars, max diff +0.00000000), 041_mt2b/f10 pass (3850 bars, max diff +0.00000000), 041_mt2b/f11 pass (3850 bars, max diff +0.00000000), 041_mt2b/f12 pass (3850 bars, max diff +0.00000000), 041_mt2b/f13 pass (3850 bars, max diff +0.00000000), 041_mt2b/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2b/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2b/f02 0.314, 041_mt2b/f03 0.326, 041_mt2b/f04 0.326, 041_mt2b/f05 0.326, 041_mt2b/f06 0.326, 041_mt2b/f07 0.326, 041_mt2b/f08 0.326, 041_mt2b/f09 0.326, 041_mt2b/f10 0.326, 041_mt2b/f11 0.326, 041_mt2b/f12 0.326, 041_mt2b/f13 0.326, 041_mt2b/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4844 [+0.4505, +0.5167] | +0.4968 [+0.4725, +0.5223] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4861 [+0.4598, +0.5117] | +0.4947 [+0.4723, +0.5179] |
| tree | +0.4835 [+0.4524, +0.5125] | +0.4984 [+0.4755, +0.5218] |
| null | +0.4886 [+0.4575, +0.5183] | +0.4978 [+0.4733, +0.5226] |
| positive_control | +0.4999 [+0.4926, +0.5073] | +0.5005 [+0.4946, +0.5067] |
| model_minus_persistence | -0.0013 [-0.0418, +0.0382] | +0.0155 [-0.0197, +0.0499] |
| model_minus_linear | -0.0017 [-0.0145, +0.0102] | +0.0022 [-0.0075, +0.0121] |
| model_minus_tree | +0.0009 [-0.0063, +0.0084] | -0.0016 [-0.0082, +0.0053] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7703 [+0.7379, +0.8041] | +0.8012 [+0.7728, +0.8302] |
| persistence | +0.4778 [+0.4557, +0.5010] | +0.4998 [+0.4728, +0.5264] |
| linear | +0.7074 [+0.6831, +0.7322] | +0.7192 [+0.6948, +0.7445] |
| tree | +0.7605 [+0.7292, +0.7919] | +0.7787 [+0.7532, +0.8051] |
| null | +0.5576 [+0.5245, +0.5902] | +0.6015 [+0.5733, +0.6299] |
| positive_control | +0.6855 [+0.6786, +0.6927] | +0.6842 [+0.6780, +0.6914] |
| model_minus_persistence | +0.2925 [+0.2546, +0.3333] | +0.3014 [+0.2635, +0.3420] |
| model_minus_linear | +0.0629 [+0.0489, +0.0772] | +0.0820 [+0.0705, +0.0937] |
| model_minus_tree | +0.0098 [+0.0022, +0.0171] | +0.0225 [+0.0147, +0.0301] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.794; top-decile net -6.42 [-21.10, +8.95]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +57.95 | +47.95 |
| 2 | 51694 | +18.18 | +8.18 |
| 3 | 51694 | +10.33 | +0.33 |
| 4 | 51694 | +5.67 | -4.33 |
| 5 | 51694 | +4.35 | -5.65 |
| 6 | 51694 | -0.31 | -10.31 |
| 7 | 51694 | -1.34 | -11.34 |
| 8 | 51694 | -0.71 | -10.71 |
| 9 | 51694 | +0.66 | -9.34 |
| 10 | 51694 | +3.58 | -6.42 |

**late**: monotonicity -0.600; top-decile net -6.97 [-23.74, +9.26]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +16.25 | +6.25 |
| 2 | 60000 | +4.88 | -5.12 |
| 3 | 60000 | -2.94 | -12.94 |
| 4 | 60000 | -7.94 | -17.94 |
| 5 | 60000 | -10.55 | -20.55 |
| 6 | 60000 | -9.75 | -19.75 |
| 7 | 60000 | -8.99 | -18.99 |
| 8 | 60000 | -14.02 | -24.02 |
| 9 | 60000 | -11.90 | -21.90 |
| 10 | 60000 | +3.03 | -6.97 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4993 [+0.4699, +0.5270] | +0.5002 [+0.4789, +0.5225] |
| bbw_hi=True | +0.4810 [+0.4423, +0.5187] | +0.4911 [+0.4642, +0.5189] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4880 [+0.4559, +0.5182] | +0.4991 [+0.4765, +0.5235] |
| candidate=True | +0.4481 [+0.3599, +0.5326] | +0.5027 [+0.4353, +0.5747] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4867 [+0.4428, +0.5292] | +0.5016 [+0.4632, +0.5431] |
| pair=AVAX/USDT | +0.4693 [+0.4269, +0.5142] | +0.4958 [+0.4567, +0.5360] |
| pair=BCH/USDT | +0.4958 [+0.4522, +0.5345] | +0.5045 [+0.4702, +0.5381] |
| pair=DOT/USDT | +0.4840 [+0.4384, +0.5286] | +0.4974 [+0.4630, +0.5331] |
| pair=LINK/USDT | +0.4846 [+0.4426, +0.5282] | +0.4991 [+0.4611, +0.5399] |
| pair=LTC/USDT | +0.4992 [+0.4556, +0.5413] | +0.5086 [+0.4717, +0.5465] |
| pair=NEAR/USDT | +0.4785 [+0.4332, +0.5234] | +0.4965 [+0.4577, +0.5355] |
| pair=SOL/USDT | +0.4678 [+0.4235, +0.5137] | +0.4866 [+0.4492, +0.5257] |
| pair=XRP/USDT | +0.4855 [+0.4363, +0.5296] | +0.4900 [+0.4529, +0.5291] |
| pair=ZEC/USDT | +0.4973 [+0.4593, +0.5358] | +0.4969 [+0.4557, +0.5382] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4821 [+0.4403, +0.5241] | +0.4967 [+0.4651, +0.5278] |
| short_warmup=True | +0.4897 [+0.4400, +0.5385] | +0.4966 [+0.4538, +0.5399] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5082 [+0.4776, +0.5385] | +0.5029 [+0.4781, +0.5272] |
| volreg_on=True | +0.4708 [+0.4265, +0.5168] | +0.4849 [+0.4495, +0.5194] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2b/f02 | +0.228680 | False | -0.003920 | unavailable | unavailable |
| 041_mt2b/f03 | +0.209880 | False | -0.006132 | unavailable | unavailable |
| 041_mt2b/f04 | +0.247264 | False | -0.005556 | unavailable | unavailable |
| 041_mt2b/f05 | +0.238676 | False | -0.002658 | unavailable | unavailable |
| 041_mt2b/f06 | +0.241801 | False | -0.002466 | unavailable | unavailable |
| 041_mt2b/f07 | +0.254646 | False | -0.010729 | unavailable | unavailable |
| 041_mt2b/f08 | +0.239471 | False | -0.006462 | unavailable | unavailable |
| 041_mt2b/f09 | +0.252989 | False | -0.000215 | unavailable | unavailable |
| 041_mt2b/f10 | +0.255425 | False | +0.002385 | unavailable | unavailable |
| 041_mt2b/f11 | +0.268426 | False | -0.002690 | unavailable | unavailable |
| 041_mt2b/f12 | +0.259411 | False | -0.003944 | unavailable | unavailable |
| 041_mt2b/f13 | +0.259557 | False | +0.002448 | unavailable | unavailable |
| 041_mt2b/f14 | +0.257135 | False | -0.006085 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnmt2@1
- plan sha ae67f483c7f145b4; commit 86263530; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

