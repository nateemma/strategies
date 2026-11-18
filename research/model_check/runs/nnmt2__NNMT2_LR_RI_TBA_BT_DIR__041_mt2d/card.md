# Model card: nnmt2 / NNMT2_LR_RI_TBA_BT_DIR / plan 041_mt2d

## Verdict (signal): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | yes |
| early_ci_above_chance | yes |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | yes |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 041_mt2d/f02 pass (3465 bars, max diff +0.00000000), 041_mt2d/f03 pass (3850 bars, max diff +0.00000000), 041_mt2d/f04 pass (3850 bars, max diff +0.00000000), 041_mt2d/f05 pass (3850 bars, max diff +0.00000000), 041_mt2d/f06 pass (3850 bars, max diff +0.00000000), 041_mt2d/f07 pass (3850 bars, max diff +0.00000000), 041_mt2d/f08 pass (3850 bars, max diff +0.00000000), 041_mt2d/f09 pass (3850 bars, max diff +0.00000000), 041_mt2d/f10 pass (3850 bars, max diff +0.00000000), 041_mt2d/f11 pass (3850 bars, max diff +0.00000000), 041_mt2d/f12 pass (3850 bars, max diff +0.00000000), 041_mt2d/f13 pass (3850 bars, max diff +0.00000000), 041_mt2d/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2d/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2d/f02 0.314, 041_mt2d/f03 0.326, 041_mt2d/f04 0.326, 041_mt2d/f05 0.326, 041_mt2d/f06 0.326, 041_mt2d/f07 0.326, 041_mt2d/f08 0.326, 041_mt2d/f09 0.326, 041_mt2d/f10 0.326, 041_mt2d/f11 0.326, 041_mt2d/f12 0.326, 041_mt2d/f13 0.326, 041_mt2d/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5146 [+0.5000, +0.5294] | +0.5224 [+0.5094, +0.5345] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5189 [+0.5064, +0.5322] | +0.5227 [+0.5108, +0.5338] |
| tree | +0.5212 [+0.5090, +0.5340] | +0.5227 [+0.5115, +0.5328] |
| null | +0.5046 [+0.4914, +0.5182] | +0.5018 [+0.4895, +0.5145] |
| positive_control | +0.5976 [+0.5911, +0.6043] | +0.5919 [+0.5866, +0.5974] |
| model_minus_persistence | +0.0289 [-0.0042, +0.0613] | +0.0411 [+0.0090, +0.0758] |
| model_minus_linear | -0.0043 [-0.0131, +0.0047] | -0.0003 [-0.0097, +0.0089] |
| model_minus_tree | -0.0066 [-0.0146, +0.0011] | -0.0003 [-0.0078, +0.0070] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5496 [+0.5350, +0.5639] | +0.5652 [+0.5524, +0.5776] |
| persistence | +0.4860 [+0.4626, +0.5112] | +0.4748 [+0.4482, +0.4999] |
| linear | +0.5565 [+0.5448, +0.5688] | +0.5677 [+0.5563, +0.5786] |
| tree | +0.5589 [+0.5473, +0.5711] | +0.5689 [+0.5583, +0.5792] |
| null | +0.5007 [+0.4864, +0.5143] | +0.5025 [+0.4900, +0.5149] |
| positive_control | +0.6825 [+0.6765, +0.6888] | +0.6813 [+0.6764, +0.6864] |
| model_minus_persistence | +0.0635 [+0.0307, +0.0947] | +0.0904 [+0.0594, +0.1234] |
| model_minus_linear | -0.0069 [-0.0157, +0.0022] | -0.0025 [-0.0109, +0.0063] |
| model_minus_tree | -0.0093 [-0.0169, -0.0016] | -0.0037 [-0.0108, +0.0035] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.964; top-decile net +19.68 [+0.29, +38.83]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -3.54 | -13.54 |
| 2 | 51694 | -3.79 | -13.79 |
| 3 | 51694 | +1.20 | -8.80 |
| 4 | 51694 | +0.07 | -9.93 |
| 5 | 51694 | +3.24 | -6.76 |
| 6 | 51694 | +10.99 | +0.99 |
| 7 | 51694 | +18.71 | +8.71 |
| 8 | 51694 | +21.91 | +11.90 |
| 9 | 51694 | +19.90 | +9.90 |
| 10 | 51694 | +29.68 | +19.68 |

**late**: monotonicity +1.000; top-decile net +17.22 [-5.31, +39.64]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60001 | -25.77 | -35.77 |
| 2 | 59999 | -17.36 | -27.36 |
| 3 | 60000 | -15.86 | -25.86 |
| 4 | 60000 | -10.70 | -20.70 |
| 5 | 60000 | -6.17 | -16.16 |
| 6 | 60001 | -4.74 | -14.73 |
| 7 | 60000 | +0.19 | -9.81 |
| 8 | 59999 | +1.85 | -8.15 |
| 9 | 60000 | +9.38 | -0.62 |
| 10 | 60000 | +27.22 | +17.22 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5111 [+0.4963, +0.5264] | +0.5213 [+0.5079, +0.5341] |
| bbw_hi=True | +0.5132 [+0.4947, +0.5313] | +0.5238 [+0.5077, +0.5391] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5125 [+0.4986, +0.5258] | +0.5221 [+0.5099, +0.5340] |
| candidate=True | +0.5123 [+0.4799, +0.5471] | +0.5168 [+0.4723, +0.5590] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5297 [+0.5053, +0.5530] | +0.5404 [+0.5172, +0.5627] |
| pair=AVAX/USDT | +0.5107 [+0.4844, +0.5357] | +0.5002 [+0.4790, +0.5214] |
| pair=BCH/USDT | +0.5193 [+0.4949, +0.5453] | +0.5292 [+0.5086, +0.5500] |
| pair=DOT/USDT | +0.5118 [+0.4849, +0.5367] | +0.5217 [+0.5018, +0.5421] |
| pair=LINK/USDT | +0.4938 [+0.4676, +0.5196] | +0.5031 [+0.4820, +0.5243] |
| pair=LTC/USDT | +0.5028 [+0.4760, +0.5292] | +0.5149 [+0.4929, +0.5379] |
| pair=NEAR/USDT | +0.5112 [+0.4851, +0.5365] | +0.5434 [+0.5175, +0.5673] |
| pair=SOL/USDT | +0.5108 [+0.4857, +0.5367] | +0.4973 [+0.4747, +0.5209] |
| pair=XRP/USDT | +0.5289 [+0.5023, +0.5557] | +0.5149 [+0.4918, +0.5381] |
| pair=ZEC/USDT | +0.5414 [+0.5137, +0.5676] | +0.5525 [+0.5247, +0.5802] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5167 [+0.4986, +0.5352] | +0.5217 [+0.5060, +0.5367] |
| short_warmup=True | +0.5103 [+0.4819, +0.5391] | +0.5240 [+0.5026, +0.5449] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5120 [+0.4954, +0.5294] | +0.5253 [+0.5110, +0.5389] |
| volreg_on=True | +0.5142 [+0.4916, +0.5367] | +0.5186 [+0.4976, +0.5395] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2d/f02 | +0.037694 | False | +0.008489 | unavailable | unavailable |
| 041_mt2d/f03 | +0.035117 | False | +0.032350 | unavailable | unavailable |
| 041_mt2d/f04 | +0.034582 | False | +0.023268 | unavailable | unavailable |
| 041_mt2d/f05 | +0.038926 | False | +0.026053 | unavailable | unavailable |
| 041_mt2d/f06 | +0.038659 | False | +0.035900 | unavailable | unavailable |
| 041_mt2d/f07 | +0.047253 | False | +0.039834 | unavailable | unavailable |
| 041_mt2d/f08 | +0.045793 | False | +0.009525 | unavailable | unavailable |
| 041_mt2d/f09 | +0.061544 | False | +0.037467 | unavailable | unavailable |
| 041_mt2d/f10 | +0.066131 | False | +0.024297 | unavailable | unavailable |
| 041_mt2d/f11 | +0.060032 | False | +0.034663 | unavailable | unavailable |
| 041_mt2d/f12 | +0.069093 | False | +0.013639 | unavailable | unavailable |
| 041_mt2d/f13 | +0.058771 | False | +0.015500 | unavailable | unavailable |
| 041_mt2d/f14 | +0.057576 | False | +0.029294 | unavailable | unavailable |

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
- replay agreement: 041_mt2d/f02 pass (3465 bars, max diff +0.00000000), 041_mt2d/f03 pass (3850 bars, max diff +0.00000000), 041_mt2d/f04 pass (3850 bars, max diff +0.00000000), 041_mt2d/f05 pass (3850 bars, max diff +0.00000000), 041_mt2d/f06 pass (3850 bars, max diff +0.00000000), 041_mt2d/f07 pass (3850 bars, max diff +0.00000000), 041_mt2d/f08 pass (3850 bars, max diff +0.00000000), 041_mt2d/f09 pass (3850 bars, max diff +0.00000000), 041_mt2d/f10 pass (3850 bars, max diff +0.00000000), 041_mt2d/f11 pass (3850 bars, max diff +0.00000000), 041_mt2d/f12 pass (3850 bars, max diff +0.00000000), 041_mt2d/f13 pass (3850 bars, max diff +0.00000000), 041_mt2d/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2d/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2d/f02 0.314, 041_mt2d/f03 0.326, 041_mt2d/f04 0.326, 041_mt2d/f05 0.326, 041_mt2d/f06 0.326, 041_mt2d/f07 0.326, 041_mt2d/f08 0.326, 041_mt2d/f09 0.326, 041_mt2d/f10 0.326, 041_mt2d/f11 0.326, 041_mt2d/f12 0.326, 041_mt2d/f13 0.326, 041_mt2d/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5147 [+0.4876, +0.5442] | +0.4954 [+0.4674, +0.5239] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5163 [+0.4894, +0.5444] | +0.4974 [+0.4735, +0.5214] |
| tree | +0.5135 [+0.4850, +0.5410] | +0.5057 [+0.4803, +0.5317] |
| null | +0.4986 [+0.4695, +0.5288] | +0.4942 [+0.4671, +0.5211] |
| positive_control | +0.5123 [+0.5052, +0.5195] | +0.5097 [+0.5034, +0.5159] |
| model_minus_persistence | +0.0289 [-0.0119, +0.0691] | +0.0140 [-0.0298, +0.0579] |
| model_minus_linear | -0.0016 [-0.0153, +0.0129] | -0.0020 [-0.0185, +0.0156] |
| model_minus_tree | +0.0011 [-0.0147, +0.0168] | -0.0103 [-0.0338, +0.0136] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9292 [+0.9215, +0.9367] | +0.9234 [+0.9160, +0.9311] |
| persistence | +0.4970 [+0.4722, +0.5227] | +0.4756 [+0.4533, +0.4972] |
| linear | +0.9154 [+0.9071, +0.9238] | +0.9092 [+0.9023, +0.9165] |
| tree | +0.9343 [+0.9266, +0.9423] | +0.9263 [+0.9196, +0.9334] |
| null | +0.5516 [+0.5278, +0.5748] | +0.5930 [+0.5742, +0.6106] |
| positive_control | +0.7544 [+0.7508, +0.7579] | +0.7555 [+0.7524, +0.7585] |
| model_minus_persistence | +0.4323 [+0.4048, +0.4592] | +0.4478 [+0.4226, +0.4740] |
| model_minus_linear | +0.0138 [+0.0098, +0.0177] | +0.0142 [+0.0102, +0.0183] |
| model_minus_tree | -0.0051 [-0.0082, -0.0021] | -0.0029 [-0.0056, -0.0001] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.976; top-decile net +27.57 [+0.70, +54.30]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -2.21 | -12.21 |
| 2 | 51694 | -3.93 | -13.93 |
| 3 | 51694 | -0.93 | -10.93 |
| 4 | 51694 | +0.42 | -9.58 |
| 5 | 51694 | +0.29 | -9.71 |
| 6 | 51694 | +1.84 | -8.16 |
| 7 | 51694 | +8.37 | -1.63 |
| 8 | 51694 | +19.65 | +9.65 |
| 9 | 51694 | +37.29 | +27.29 |
| 10 | 51694 | +37.57 | +27.57 |

**late**: monotonicity +0.261; top-decile net +9.53 [-21.69, +39.71]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -5.50 | -15.50 |
| 2 | 60000 | -1.96 | -11.96 |
| 3 | 60000 | -5.52 | -15.52 |
| 4 | 60000 | -7.95 | -17.95 |
| 5 | 60000 | -9.29 | -19.29 |
| 6 | 60000 | -12.32 | -22.32 |
| 7 | 60000 | -15.54 | -25.54 |
| 8 | 60000 | -3.17 | -13.17 |
| 9 | 60000 | -0.22 | -10.22 |
| 10 | 60000 | +19.53 | +9.53 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4953 [+0.4576, +0.5337] | +0.4854 [+0.4417, +0.5313] |
| bbw_hi=True | +0.5150 [+0.4831, +0.5464] | +0.5045 [+0.4756, +0.5324] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5106 [+0.4848, +0.5376] | +0.4934 [+0.4664, +0.5204] |
| candidate=True | +0.5025 [+0.4748, +0.5313] | +0.5024 [+0.4708, +0.5337] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5206 [+0.4832, +0.5598] | +0.4914 [+0.4578, +0.5253] |
| pair=AVAX/USDT | +0.5219 [+0.4824, +0.5616] | +0.4924 [+0.4561, +0.5285] |
| pair=BCH/USDT | +0.5092 [+0.4714, +0.5476] | +0.5022 [+0.4663, +0.5372] |
| pair=DOT/USDT | +0.5140 [+0.4750, +0.5559] | +0.4888 [+0.4572, +0.5217] |
| pair=LINK/USDT | +0.5118 [+0.4751, +0.5517] | +0.4864 [+0.4507, +0.5223] |
| pair=LTC/USDT | +0.4955 [+0.4500, +0.5375] | +0.4965 [+0.4591, +0.5342] |
| pair=NEAR/USDT | +0.5257 [+0.4882, +0.5634] | +0.4938 [+0.4598, +0.5280] |
| pair=SOL/USDT | +0.5291 [+0.4857, +0.5709] | +0.4930 [+0.4565, +0.5314] |
| pair=XRP/USDT | +0.5193 [+0.4770, +0.5663] | +0.4964 [+0.4584, +0.5356] |
| pair=ZEC/USDT | +0.5178 [+0.4849, +0.5534] | +0.5179 [+0.4835, +0.5558] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5215 [+0.4866, +0.5566] | +0.5010 [+0.4670, +0.5349] |
| short_warmup=True | +0.5002 [+0.4464, +0.5548] | +0.4844 [+0.4359, +0.5363] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4944 [+0.4635, +0.5256] | +0.4812 [+0.4489, +0.5160] |
| volreg_on=True | +0.5270 [+0.4869, +0.5654] | +0.5159 [+0.4800, +0.5538] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2d/f02 | +0.253615 | False | +0.003599 | unavailable | unavailable |
| 041_mt2d/f03 | +0.317679 | False | +0.004706 | unavailable | unavailable |
| 041_mt2d/f04 | +0.350513 | False | +0.005966 | unavailable | unavailable |
| 041_mt2d/f05 | +0.332838 | False | +0.002856 | unavailable | unavailable |
| 041_mt2d/f06 | +0.342916 | False | +0.003589 | unavailable | unavailable |
| 041_mt2d/f07 | +0.375103 | False | +0.006946 | unavailable | unavailable |
| 041_mt2d/f08 | +0.380572 | False | +0.000349 | unavailable | unavailable |
| 041_mt2d/f09 | +0.342811 | False | +0.001974 | unavailable | unavailable |
| 041_mt2d/f10 | +0.324004 | False | -0.001553 | unavailable | unavailable |
| 041_mt2d/f11 | +0.370143 | False | +0.004794 | unavailable | unavailable |
| 041_mt2d/f12 | +0.348887 | False | +0.002900 | unavailable | unavailable |
| 041_mt2d/f13 | +0.312179 | False | -0.002614 | unavailable | unavailable |
| 041_mt2d/f14 | +0.286391 | False | +0.004758 | unavailable | unavailable |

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
- replay agreement: 041_mt2d/f02 pass (3465 bars, max diff +0.00000000), 041_mt2d/f03 pass (3850 bars, max diff +0.00000000), 041_mt2d/f04 pass (3850 bars, max diff +0.00000000), 041_mt2d/f05 pass (3850 bars, max diff +0.00000000), 041_mt2d/f06 pass (3850 bars, max diff +0.00000000), 041_mt2d/f07 pass (3850 bars, max diff +0.00000000), 041_mt2d/f08 pass (3850 bars, max diff +0.00000000), 041_mt2d/f09 pass (3850 bars, max diff +0.00000000), 041_mt2d/f10 pass (3850 bars, max diff +0.00000000), 041_mt2d/f11 pass (3850 bars, max diff +0.00000000), 041_mt2d/f12 pass (3850 bars, max diff +0.00000000), 041_mt2d/f13 pass (3850 bars, max diff +0.00000000), 041_mt2d/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2d/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2d/f02 0.314, 041_mt2d/f03 0.326, 041_mt2d/f04 0.326, 041_mt2d/f05 0.326, 041_mt2d/f06 0.326, 041_mt2d/f07 0.326, 041_mt2d/f08 0.326, 041_mt2d/f09 0.326, 041_mt2d/f10 0.326, 041_mt2d/f11 0.326, 041_mt2d/f12 0.326, 041_mt2d/f13 0.326, 041_mt2d/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4850 [+0.4529, +0.5148] | +0.5000 [+0.4759, +0.5242] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4882 [+0.4634, +0.5115] | +0.4931 [+0.4720, +0.5141] |
| tree | +0.4840 [+0.4564, +0.5109] | +0.4991 [+0.4783, +0.5203] |
| null | +0.4917 [+0.4631, +0.5191] | +0.4990 [+0.4753, +0.5224] |
| positive_control | +0.4996 [+0.4951, +0.5042] | +0.5001 [+0.4965, +0.5037] |
| model_minus_persistence | -0.0008 [-0.0396, +0.0364] | +0.0186 [-0.0157, +0.0533] |
| model_minus_linear | -0.0032 [-0.0179, +0.0101] | +0.0068 [-0.0048, +0.0184] |
| model_minus_tree | +0.0010 [-0.0083, +0.0099] | +0.0009 [-0.0065, +0.0086] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6943 [+0.6669, +0.7212] | +0.7172 [+0.6933, +0.7406] |
| persistence | +0.4913 [+0.4702, +0.5119] | +0.4944 [+0.4693, +0.5178] |
| linear | +0.6459 [+0.6258, +0.6657] | +0.6460 [+0.6260, +0.6641] |
| tree | +0.6978 [+0.6731, +0.7224] | +0.6985 [+0.6774, +0.7181] |
| null | +0.5442 [+0.5162, +0.5733] | +0.5888 [+0.5644, +0.6139] |
| positive_control | +0.6837 [+0.6799, +0.6879] | +0.6818 [+0.6785, +0.6853] |
| model_minus_persistence | +0.2030 [+0.1686, +0.2379] | +0.2228 [+0.1904, +0.2571] |
| model_minus_linear | +0.0484 [+0.0348, +0.0622] | +0.0712 [+0.0591, +0.0836] |
| model_minus_tree | -0.0036 [-0.0115, +0.0037] | +0.0187 [+0.0108, +0.0270] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.903; top-decile net -8.35 [-23.77, +6.92]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +53.46 | +43.46 |
| 2 | 51695 | +22.32 | +12.32 |
| 3 | 51693 | +8.35 | -1.65 |
| 4 | 51694 | +6.92 | -3.08 |
| 5 | 51694 | +7.13 | -2.87 |
| 6 | 51694 | +6.58 | -3.42 |
| 7 | 51694 | -0.27 | -10.27 |
| 8 | 51694 | -5.04 | -15.04 |
| 9 | 51694 | -2.73 | -12.73 |
| 10 | 51694 | +1.65 | -8.35 |

**late**: monotonicity -0.442; top-decile net -0.10 [-17.13, +16.85]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +15.03 | +5.03 |
| 2 | 60000 | -2.32 | -12.32 |
| 3 | 60000 | -6.52 | -16.52 |
| 4 | 60000 | -6.66 | -16.66 |
| 5 | 60000 | -9.50 | -19.50 |
| 6 | 60000 | -10.84 | -20.84 |
| 7 | 60000 | -11.14 | -21.14 |
| 8 | 60000 | -11.34 | -21.34 |
| 9 | 60000 | -8.56 | -18.56 |
| 10 | 60000 | +9.90 | -0.10 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5013 [+0.4728, +0.5281] | +0.5047 [+0.4812, +0.5276] |
| bbw_hi=True | +0.4821 [+0.4481, +0.5176] | +0.4946 [+0.4696, +0.5209] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4888 [+0.4593, +0.5156] | +0.5010 [+0.4783, +0.5244] |
| candidate=True | +0.4778 [+0.4295, +0.5294] | +0.4929 [+0.4447, +0.5424] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4867 [+0.4456, +0.5284] | +0.5067 [+0.4687, +0.5474] |
| pair=AVAX/USDT | +0.4722 [+0.4324, +0.5124] | +0.4998 [+0.4639, +0.5372] |
| pair=BCH/USDT | +0.4954 [+0.4557, +0.5332] | +0.5023 [+0.4691, +0.5354] |
| pair=DOT/USDT | +0.4789 [+0.4375, +0.5209] | +0.5003 [+0.4659, +0.5352] |
| pair=LINK/USDT | +0.4882 [+0.4474, +0.5299] | +0.4971 [+0.4611, +0.5349] |
| pair=LTC/USDT | +0.5021 [+0.4619, +0.5412] | +0.5088 [+0.4731, +0.5452] |
| pair=NEAR/USDT | +0.4770 [+0.4351, +0.5189] | +0.5043 [+0.4663, +0.5426] |
| pair=SOL/USDT | +0.4678 [+0.4258, +0.5127] | +0.4887 [+0.4540, +0.5248] |
| pair=XRP/USDT | +0.4765 [+0.4311, +0.5185] | +0.4936 [+0.4593, +0.5290] |
| pair=ZEC/USDT | +0.4992 [+0.4612, +0.5371] | +0.5053 [+0.4651, +0.5455] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4824 [+0.4436, +0.5209] | +0.4991 [+0.4693, +0.5289] |
| short_warmup=True | +0.4907 [+0.4413, +0.5408] | +0.5011 [+0.4587, +0.5413] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5108 [+0.4812, +0.5406] | +0.5067 [+0.4822, +0.5306] |
| volreg_on=True | +0.4686 [+0.4274, +0.5124] | +0.4886 [+0.4538, +0.5210] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2d/f02 | +0.152093 | False | -0.007819 | unavailable | unavailable |
| 041_mt2d/f03 | +0.130110 | False | -0.007105 | unavailable | unavailable |
| 041_mt2d/f04 | +0.129500 | False | -0.016281 | unavailable | unavailable |
| 041_mt2d/f05 | +0.136822 | False | -0.006222 | unavailable | unavailable |
| 041_mt2d/f06 | +0.131974 | False | -0.005595 | unavailable | unavailable |
| 041_mt2d/f07 | +0.149258 | False | -0.015686 | unavailable | unavailable |
| 041_mt2d/f08 | +0.144387 | False | -0.007830 | unavailable | unavailable |
| 041_mt2d/f09 | +0.149871 | False | +0.002698 | unavailable | unavailable |
| 041_mt2d/f10 | +0.192260 | False | +0.004187 | unavailable | unavailable |
| 041_mt2d/f11 | +0.199359 | False | -0.002190 | unavailable | unavailable |
| 041_mt2d/f12 | +0.197209 | False | -0.005494 | unavailable | unavailable |
| 041_mt2d/f13 | +0.189391 | False | +0.004212 | unavailable | unavailable |
| 041_mt2d/f14 | +0.191271 | False | -0.006704 | unavailable | unavailable |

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
- replay agreement: 041_mt2d/f02 pass (3465 bars, max diff +0.00000000), 041_mt2d/f03 pass (3850 bars, max diff +0.00000000), 041_mt2d/f04 pass (3850 bars, max diff +0.00000000), 041_mt2d/f05 pass (3850 bars, max diff +0.00000000), 041_mt2d/f06 pass (3850 bars, max diff +0.00000000), 041_mt2d/f07 pass (3850 bars, max diff +0.00000000), 041_mt2d/f08 pass (3850 bars, max diff +0.00000000), 041_mt2d/f09 pass (3850 bars, max diff +0.00000000), 041_mt2d/f10 pass (3850 bars, max diff +0.00000000), 041_mt2d/f11 pass (3850 bars, max diff +0.00000000), 041_mt2d/f12 pass (3850 bars, max diff +0.00000000), 041_mt2d/f13 pass (3850 bars, max diff +0.00000000), 041_mt2d/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2d/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2d/f02 0.314, 041_mt2d/f03 0.326, 041_mt2d/f04 0.326, 041_mt2d/f05 0.326, 041_mt2d/f06 0.326, 041_mt2d/f07 0.326, 041_mt2d/f08 0.326, 041_mt2d/f09 0.326, 041_mt2d/f10 0.326, 041_mt2d/f11 0.326, 041_mt2d/f12 0.326, 041_mt2d/f13 0.326, 041_mt2d/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4819 [+0.4480, +0.5142] | +0.4969 [+0.4705, +0.5241] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4864 [+0.4596, +0.5125] | +0.4955 [+0.4719, +0.5195] |
| tree | +0.4841 [+0.4520, +0.5142] | +0.4995 [+0.4757, +0.5240] |
| null | +0.4911 [+0.4595, +0.5207] | +0.4978 [+0.4712, +0.5237] |
| positive_control | +0.4988 [+0.4906, +0.5068] | +0.5009 [+0.4936, +0.5081] |
| model_minus_persistence | -0.0038 [-0.0452, +0.0360] | +0.0155 [-0.0213, +0.0519] |
| model_minus_linear | -0.0044 [-0.0149, +0.0054] | +0.0013 [-0.0083, +0.0111] |
| model_minus_tree | -0.0022 [-0.0103, +0.0061] | -0.0026 [-0.0092, +0.0039] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7810 [+0.7457, +0.8151] | +0.8146 [+0.7842, +0.8459] |
| persistence | +0.4851 [+0.4627, +0.5080] | +0.5025 [+0.4755, +0.5292] |
| linear | +0.7305 [+0.7041, +0.7573] | +0.7361 [+0.7096, +0.7624] |
| tree | +0.7782 [+0.7450, +0.8103] | +0.7924 [+0.7651, +0.8206] |
| null | +0.5424 [+0.5068, +0.5764] | +0.5874 [+0.5574, +0.6187] |
| positive_control | +0.6845 [+0.6768, +0.6929] | +0.6845 [+0.6768, +0.6927] |
| model_minus_persistence | +0.2959 [+0.2552, +0.3369] | +0.3121 [+0.2743, +0.3548] |
| model_minus_linear | +0.0505 [+0.0379, +0.0633] | +0.0784 [+0.0671, +0.0900] |
| model_minus_tree | +0.0027 [-0.0076, +0.0126] | +0.0221 [+0.0146, +0.0295] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.842; top-decile net -8.39 [-22.77, +5.93]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +52.74 | +42.74 |
| 2 | 51694 | +22.20 | +12.21 |
| 3 | 51694 | +15.02 | +5.02 |
| 4 | 51694 | +11.95 | +1.95 |
| 5 | 51694 | +6.27 | -3.73 |
| 6 | 51694 | +1.44 | -8.56 |
| 7 | 51694 | -4.44 | -14.44 |
| 8 | 51694 | -5.39 | -15.39 |
| 9 | 51694 | -3.02 | -13.03 |
| 10 | 51694 | +1.60 | -8.39 |

**late**: monotonicity -0.285; top-decile net -6.29 [-23.83, +10.83]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +21.86 | +11.86 |
| 2 | 60000 | +7.26 | -2.74 |
| 3 | 60000 | -6.03 | -16.03 |
| 4 | 60000 | -11.40 | -21.40 |
| 5 | 60000 | -16.33 | -26.33 |
| 6 | 60000 | -12.13 | -22.13 |
| 7 | 60000 | -10.35 | -20.35 |
| 8 | 60000 | -10.95 | -20.95 |
| 9 | 60000 | -7.57 | -17.57 |
| 10 | 60000 | +3.71 | -6.29 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4976 [+0.4676, +0.5258] | +0.5017 [+0.4780, +0.5257] |
| bbw_hi=True | +0.4794 [+0.4414, +0.5164] | +0.4891 [+0.4599, +0.5200] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4859 [+0.4541, +0.5147] | +0.4985 [+0.4732, +0.5248] |
| candidate=True | +0.4682 [+0.4130, +0.5250] | +0.4750 [+0.4242, +0.5271] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4837 [+0.4388, +0.5281] | +0.5017 [+0.4621, +0.5435] |
| pair=AVAX/USDT | +0.4668 [+0.4255, +0.5099] | +0.4958 [+0.4567, +0.5369] |
| pair=BCH/USDT | +0.4955 [+0.4528, +0.5359] | +0.5038 [+0.4692, +0.5400] |
| pair=DOT/USDT | +0.4727 [+0.4267, +0.5187] | +0.4983 [+0.4623, +0.5357] |
| pair=LINK/USDT | +0.4875 [+0.4444, +0.5322] | +0.5009 [+0.4629, +0.5418] |
| pair=LTC/USDT | +0.5034 [+0.4595, +0.5454] | +0.5064 [+0.4684, +0.5452] |
| pair=NEAR/USDT | +0.4713 [+0.4281, +0.5151] | +0.5001 [+0.4604, +0.5410] |
| pair=SOL/USDT | +0.4647 [+0.4190, +0.5111] | +0.4857 [+0.4470, +0.5255] |
| pair=XRP/USDT | +0.4763 [+0.4276, +0.5205] | +0.4888 [+0.4504, +0.5282] |
| pair=ZEC/USDT | +0.4913 [+0.4512, +0.5300] | +0.4929 [+0.4510, +0.5342] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4782 [+0.4366, +0.5194] | +0.4974 [+0.4640, +0.5309] |
| short_warmup=True | +0.4905 [+0.4385, +0.5403] | +0.4951 [+0.4492, +0.5402] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5063 [+0.4765, +0.5363] | +0.5037 [+0.4771, +0.5300] |
| volreg_on=True | +0.4682 [+0.4236, +0.5148] | +0.4834 [+0.4455, +0.5201] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2d/f02 | +0.222430 | False | -0.004790 | unavailable | unavailable |
| 041_mt2d/f03 | +0.199963 | False | -0.005392 | unavailable | unavailable |
| 041_mt2d/f04 | +0.248798 | False | -0.006918 | unavailable | unavailable |
| 041_mt2d/f05 | +0.248806 | False | -0.003242 | unavailable | unavailable |
| 041_mt2d/f06 | +0.243638 | False | -0.004440 | unavailable | unavailable |
| 041_mt2d/f07 | +0.265366 | False | -0.010545 | unavailable | unavailable |
| 041_mt2d/f08 | +0.246983 | False | -0.003478 | unavailable | unavailable |
| 041_mt2d/f09 | +0.266438 | False | -0.000681 | unavailable | unavailable |
| 041_mt2d/f10 | +0.267767 | False | +0.002035 | unavailable | unavailable |
| 041_mt2d/f11 | +0.272301 | False | -0.003819 | unavailable | unavailable |
| 041_mt2d/f12 | +0.270462 | False | -0.003831 | unavailable | unavailable |
| 041_mt2d/f13 | +0.265022 | False | +0.002065 | unavailable | unavailable |
| 041_mt2d/f14 | +0.262984 | False | -0.006167 | unavailable | unavailable |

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
- replay agreement: 041_mt2d/f02 pass (3465 bars, max diff +0.00000000), 041_mt2d/f03 pass (3850 bars, max diff +0.00000000), 041_mt2d/f04 pass (3850 bars, max diff +0.00000000), 041_mt2d/f05 pass (3850 bars, max diff +0.00000000), 041_mt2d/f06 pass (3850 bars, max diff +0.00000000), 041_mt2d/f07 pass (3850 bars, max diff +0.00000000), 041_mt2d/f08 pass (3850 bars, max diff +0.00000000), 041_mt2d/f09 pass (3850 bars, max diff +0.00000000), 041_mt2d/f10 pass (3850 bars, max diff +0.00000000), 041_mt2d/f11 pass (3850 bars, max diff +0.00000000), 041_mt2d/f12 pass (3850 bars, max diff +0.00000000), 041_mt2d/f13 pass (3850 bars, max diff +0.00000000), 041_mt2d/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2d/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2d/f02 0.314, 041_mt2d/f03 0.326, 041_mt2d/f04 0.326, 041_mt2d/f05 0.326, 041_mt2d/f06 0.326, 041_mt2d/f07 0.326, 041_mt2d/f08 0.326, 041_mt2d/f09 0.326, 041_mt2d/f10 0.326, 041_mt2d/f11 0.326, 041_mt2d/f12 0.326, 041_mt2d/f13 0.326, 041_mt2d/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4818 [+0.4476, +0.5134] | +0.4980 [+0.4736, +0.5232] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4872 [+0.4617, +0.5119] | +0.4946 [+0.4732, +0.5164] |
| tree | +0.4848 [+0.4561, +0.5120] | +0.4985 [+0.4772, +0.5206] |
| null | +0.4909 [+0.4603, +0.5194] | +0.4977 [+0.4730, +0.5215] |
| positive_control | +0.4997 [+0.4934, +0.5061] | +0.5011 [+0.4962, +0.5064] |
| model_minus_persistence | -0.0040 [-0.0447, +0.0357] | +0.0167 [-0.0187, +0.0513] |
| model_minus_linear | -0.0054 [-0.0183, +0.0068] | +0.0034 [-0.0075, +0.0143] |
| model_minus_tree | -0.0030 [-0.0126, +0.0057] | -0.0005 [-0.0070, +0.0066] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7423 [+0.7109, +0.7732] | +0.7855 [+0.7581, +0.8129] |
| persistence | +0.4905 [+0.4688, +0.5130] | +0.5006 [+0.4732, +0.5260] |
| linear | +0.6946 [+0.6721, +0.7168] | +0.7115 [+0.6879, +0.7337] |
| tree | +0.7488 [+0.7210, +0.7769] | +0.7683 [+0.7437, +0.7919] |
| null | +0.5565 [+0.5255, +0.5872] | +0.6112 [+0.5838, +0.6392] |
| positive_control | +0.6853 [+0.6799, +0.6912] | +0.6836 [+0.6788, +0.6889] |
| model_minus_persistence | +0.2517 [+0.2143, +0.2905] | +0.2849 [+0.2490, +0.3230] |
| model_minus_linear | +0.0477 [+0.0339, +0.0609] | +0.0741 [+0.0626, +0.0863] |
| model_minus_tree | -0.0066 [-0.0154, +0.0016] | +0.0172 [+0.0100, +0.0247] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.879; top-decile net -9.81 [-24.49, +5.17]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +61.69 | +51.69 |
| 2 | 51694 | +19.30 | +9.30 |
| 3 | 51694 | +6.47 | -3.53 |
| 4 | 51694 | +10.23 | +0.23 |
| 5 | 51694 | +6.68 | -3.32 |
| 6 | 51694 | +1.99 | -8.01 |
| 7 | 51694 | -1.38 | -11.38 |
| 8 | 51694 | -3.87 | -13.87 |
| 9 | 51694 | -2.92 | -12.92 |
| 10 | 51694 | +0.19 | -9.81 |

**late**: monotonicity -0.370; top-decile net -4.33 [-21.89, +12.23]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +13.95 | +3.95 |
| 2 | 60000 | +2.35 | -7.65 |
| 3 | 60000 | -5.08 | -15.08 |
| 4 | 60000 | -7.51 | -17.51 |
| 5 | 60000 | -8.45 | -18.45 |
| 6 | 60000 | -11.59 | -21.59 |
| 7 | 60000 | -13.01 | -23.01 |
| 8 | 60000 | -11.68 | -21.68 |
| 9 | 60000 | -6.60 | -16.60 |
| 10 | 60000 | +5.67 | -4.33 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4974 [+0.4683, +0.5253] | +0.5017 [+0.4805, +0.5244] |
| bbw_hi=True | +0.4786 [+0.4419, +0.5159] | +0.4924 [+0.4653, +0.5210] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4859 [+0.4551, +0.5142] | +0.4993 [+0.4759, +0.5235] |
| candidate=True | +0.4604 [+0.4044, +0.5181] | +0.4830 [+0.4288, +0.5349] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4808 [+0.4383, +0.5240] | +0.5044 [+0.4653, +0.5451] |
| pair=AVAX/USDT | +0.4683 [+0.4285, +0.5113] | +0.4972 [+0.4605, +0.5364] |
| pair=BCH/USDT | +0.4933 [+0.4526, +0.5313] | +0.5051 [+0.4717, +0.5394] |
| pair=DOT/USDT | +0.4765 [+0.4330, +0.5198] | +0.4985 [+0.4646, +0.5333] |
| pair=LINK/USDT | +0.4837 [+0.4415, +0.5270] | +0.4963 [+0.4588, +0.5359] |
| pair=LTC/USDT | +0.5034 [+0.4615, +0.5430] | +0.5054 [+0.4690, +0.5424] |
| pair=NEAR/USDT | +0.4711 [+0.4289, +0.5143] | +0.4982 [+0.4601, +0.5364] |
| pair=SOL/USDT | +0.4629 [+0.4190, +0.5081] | +0.4867 [+0.4506, +0.5241] |
| pair=XRP/USDT | +0.4752 [+0.4272, +0.5179] | +0.4910 [+0.4546, +0.5275] |
| pair=ZEC/USDT | +0.4975 [+0.4587, +0.5360] | +0.5031 [+0.4616, +0.5426] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4782 [+0.4378, +0.5185] | +0.4983 [+0.4668, +0.5290] |
| short_warmup=True | +0.4897 [+0.4387, +0.5387] | +0.4968 [+0.4535, +0.5391] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5075 [+0.4784, +0.5376] | +0.5052 [+0.4803, +0.5295] |
| volreg_on=True | +0.4657 [+0.4224, +0.5110] | +0.4847 [+0.4490, +0.5189] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2d/f02 | +0.192366 | False | -0.006324 | unavailable | unavailable |
| 041_mt2d/f03 | +0.171048 | False | -0.005376 | unavailable | unavailable |
| 041_mt2d/f04 | +0.171165 | False | -0.012019 | unavailable | unavailable |
| 041_mt2d/f05 | +0.219327 | False | -0.003518 | unavailable | unavailable |
| 041_mt2d/f06 | +0.213870 | False | -0.004330 | unavailable | unavailable |
| 041_mt2d/f07 | +0.237869 | False | -0.012018 | unavailable | unavailable |
| 041_mt2d/f08 | +0.222078 | False | -0.003527 | unavailable | unavailable |
| 041_mt2d/f09 | +0.234527 | False | +0.001171 | unavailable | unavailable |
| 041_mt2d/f10 | +0.238801 | False | +0.002520 | unavailable | unavailable |
| 041_mt2d/f11 | +0.241579 | False | -0.003037 | unavailable | unavailable |
| 041_mt2d/f12 | +0.243501 | False | -0.003713 | unavailable | unavailable |
| 041_mt2d/f13 | +0.237780 | False | +0.002878 | unavailable | unavailable |
| 041_mt2d/f14 | +0.238145 | False | -0.006027 | unavailable | unavailable |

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
- replay agreement: 041_mt2d/f02 pass (3465 bars, max diff +0.00000000), 041_mt2d/f03 pass (3850 bars, max diff +0.00000000), 041_mt2d/f04 pass (3850 bars, max diff +0.00000000), 041_mt2d/f05 pass (3850 bars, max diff +0.00000000), 041_mt2d/f06 pass (3850 bars, max diff +0.00000000), 041_mt2d/f07 pass (3850 bars, max diff +0.00000000), 041_mt2d/f08 pass (3850 bars, max diff +0.00000000), 041_mt2d/f09 pass (3850 bars, max diff +0.00000000), 041_mt2d/f10 pass (3850 bars, max diff +0.00000000), 041_mt2d/f11 pass (3850 bars, max diff +0.00000000), 041_mt2d/f12 pass (3850 bars, max diff +0.00000000), 041_mt2d/f13 pass (3850 bars, max diff +0.00000000), 041_mt2d/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2d/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2d/f02 0.314, 041_mt2d/f03 0.326, 041_mt2d/f04 0.326, 041_mt2d/f05 0.326, 041_mt2d/f06 0.326, 041_mt2d/f07 0.326, 041_mt2d/f08 0.326, 041_mt2d/f09 0.326, 041_mt2d/f10 0.326, 041_mt2d/f11 0.326, 041_mt2d/f12 0.326, 041_mt2d/f13 0.326, 041_mt2d/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4900 [+0.4580, +0.5190] | +0.5022 [+0.4792, +0.5258] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4895 [+0.4646, +0.5128] | +0.4914 [+0.4701, +0.5121] |
| tree | +0.4845 [+0.4572, +0.5112] | +0.4999 [+0.4795, +0.5203] |
| null | +0.4952 [+0.4681, +0.5210] | +0.5008 [+0.4779, +0.5231] |
| positive_control | +0.4997 [+0.4960, +0.5033] | +0.5004 [+0.4974, +0.5034] |
| model_minus_persistence | +0.0043 [-0.0328, +0.0398] | +0.0208 [-0.0123, +0.0546] |
| model_minus_linear | +0.0006 [-0.0122, +0.0128] | +0.0108 [-0.0005, +0.0224] |
| model_minus_tree | +0.0056 [-0.0076, +0.0183] | +0.0023 [-0.0056, +0.0109] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6446 [+0.6213, +0.6678] | +0.6579 [+0.6374, +0.6781] |
| persistence | +0.4957 [+0.4751, +0.5165] | +0.4956 [+0.4720, +0.5180] |
| linear | +0.6067 [+0.5881, +0.6256] | +0.5951 [+0.5772, +0.6117] |
| tree | +0.6536 [+0.6309, +0.6765] | +0.6449 [+0.6268, +0.6613] |
| null | +0.5258 [+0.5005, +0.5504] | +0.5565 [+0.5357, +0.5784] |
| positive_control | +0.6841 [+0.6809, +0.6873] | +0.6824 [+0.6797, +0.6851] |
| model_minus_persistence | +0.1489 [+0.1195, +0.1797] | +0.1623 [+0.1337, +0.1923] |
| model_minus_linear | +0.0379 [+0.0269, +0.0489] | +0.0628 [+0.0520, +0.0734] |
| model_minus_tree | -0.0091 [-0.0211, +0.0020] | +0.0130 [+0.0051, +0.0211] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -1.000; top-decile net -11.66 [-26.67, +2.76]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +48.32 | +38.32 |
| 2 | 51694 | +21.33 | +11.33 |
| 3 | 51694 | +11.35 | +1.35 |
| 4 | 51694 | +10.49 | +0.49 |
| 5 | 51694 | +7.21 | -2.79 |
| 6 | 51694 | +3.81 | -6.19 |
| 7 | 51695 | -0.26 | -10.26 |
| 8 | 51693 | -0.86 | -10.86 |
| 9 | 51694 | -1.36 | -11.36 |
| 10 | 51694 | -1.66 | -11.66 |

**late**: monotonicity -0.054; top-decile net -5.94 [-23.28, +10.95]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +10.56 | +0.56 |
| 2 | 60000 | -4.81 | -14.81 |
| 3 | 60000 | -4.90 | -14.90 |
| 4 | 60000 | -9.24 | -19.24 |
| 5 | 60000 | -7.03 | -17.02 |
| 6 | 60000 | -8.96 | -18.96 |
| 7 | 60000 | -8.66 | -18.66 |
| 8 | 60000 | -8.51 | -18.51 |
| 9 | 60000 | -4.46 | -14.46 |
| 10 | 60000 | +4.06 | -5.94 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5097 [+0.4826, +0.5358] | +0.5071 [+0.4868, +0.5280] |
| bbw_hi=True | +0.4878 [+0.4550, +0.5225] | +0.4964 [+0.4715, +0.5215] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4937 [+0.4646, +0.5200] | +0.5030 [+0.4812, +0.5258] |
| candidate=True | +0.4922 [+0.4442, +0.5422] | +0.4991 [+0.4544, +0.5458] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4849 [+0.4442, +0.5243] | +0.5077 [+0.4726, +0.5438] |
| pair=AVAX/USDT | +0.4815 [+0.4447, +0.5211] | +0.5030 [+0.4692, +0.5377] |
| pair=BCH/USDT | +0.4982 [+0.4586, +0.5355] | +0.5050 [+0.4740, +0.5362] |
| pair=DOT/USDT | +0.4866 [+0.4449, +0.5283] | +0.5019 [+0.4700, +0.5351] |
| pair=LINK/USDT | +0.4911 [+0.4503, +0.5311] | +0.4984 [+0.4639, +0.5360] |
| pair=LTC/USDT | +0.5120 [+0.4719, +0.5501] | +0.5098 [+0.4750, +0.5459] |
| pair=NEAR/USDT | +0.4842 [+0.4446, +0.5227] | +0.5077 [+0.4723, +0.5439] |
| pair=SOL/USDT | +0.4716 [+0.4310, +0.5137] | +0.4910 [+0.4572, +0.5257] |
| pair=XRP/USDT | +0.4791 [+0.4361, +0.5217] | +0.4974 [+0.4645, +0.5315] |
| pair=ZEC/USDT | +0.5023 [+0.4652, +0.5381] | +0.5068 [+0.4681, +0.5456] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4885 [+0.4508, +0.5259] | +0.5012 [+0.4720, +0.5301] |
| short_warmup=True | +0.4937 [+0.4430, +0.5430] | +0.5036 [+0.4637, +0.5420] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5170 [+0.4882, +0.5458] | +0.5085 [+0.4860, +0.5322] |
| volreg_on=True | +0.4720 [+0.4305, +0.5155] | +0.4908 [+0.4582, +0.5229] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2d/f02 | +0.081383 | False | -0.016701 | unavailable | unavailable |
| 041_mt2d/f03 | +0.094536 | False | -0.007419 | unavailable | unavailable |
| 041_mt2d/f04 | +0.097087 | False | -0.018825 | unavailable | unavailable |
| 041_mt2d/f05 | +0.102003 | False | -0.007532 | unavailable | unavailable |
| 041_mt2d/f06 | +0.099609 | False | -0.010946 | unavailable | unavailable |
| 041_mt2d/f07 | +0.118064 | False | -0.017966 | unavailable | unavailable |
| 041_mt2d/f08 | +0.115683 | False | -0.011916 | unavailable | unavailable |
| 041_mt2d/f09 | +0.116539 | False | +0.002351 | unavailable | unavailable |
| 041_mt2d/f10 | +0.113563 | False | +0.009574 | unavailable | unavailable |
| 041_mt2d/f11 | +0.117468 | False | -0.002471 | unavailable | unavailable |
| 041_mt2d/f12 | +0.116042 | False | -0.008220 | unavailable | unavailable |
| 041_mt2d/f13 | +0.111766 | False | +0.009718 | unavailable | unavailable |
| 041_mt2d/f14 | +0.146007 | False | -0.009106 | unavailable | unavailable |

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
- replay agreement: 041_mt2d/f02 pass (3465 bars, max diff +0.00000000), 041_mt2d/f03 pass (3850 bars, max diff +0.00000000), 041_mt2d/f04 pass (3850 bars, max diff +0.00000000), 041_mt2d/f05 pass (3850 bars, max diff +0.00000000), 041_mt2d/f06 pass (3850 bars, max diff +0.00000000), 041_mt2d/f07 pass (3850 bars, max diff +0.00000000), 041_mt2d/f08 pass (3850 bars, max diff +0.00000000), 041_mt2d/f09 pass (3850 bars, max diff +0.00000000), 041_mt2d/f10 pass (3850 bars, max diff +0.00000000), 041_mt2d/f11 pass (3850 bars, max diff +0.00000000), 041_mt2d/f12 pass (3850 bars, max diff +0.00000000), 041_mt2d/f13 pass (3850 bars, max diff +0.00000000), 041_mt2d/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['041_mt2d/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 041_mt2d/f02 0.314, 041_mt2d/f03 0.326, 041_mt2d/f04 0.326, 041_mt2d/f05 0.326, 041_mt2d/f06 0.326, 041_mt2d/f07 0.326, 041_mt2d/f08 0.326, 041_mt2d/f09 0.326, 041_mt2d/f10 0.326, 041_mt2d/f11 0.326, 041_mt2d/f12 0.326, 041_mt2d/f13 0.326, 041_mt2d/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4827 [+0.4479, +0.5151] | +0.4980 [+0.4729, +0.5241] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4861 [+0.4598, +0.5117] | +0.4947 [+0.4723, +0.5179] |
| tree | +0.4835 [+0.4524, +0.5125] | +0.4984 [+0.4755, +0.5218] |
| null | +0.4899 [+0.4583, +0.5200] | +0.4974 [+0.4725, +0.5226] |
| positive_control | +0.4999 [+0.4926, +0.5073] | +0.5005 [+0.4946, +0.5067] |
| model_minus_persistence | -0.0031 [-0.0436, +0.0363] | +0.0167 [-0.0188, +0.0523] |
| model_minus_linear | -0.0035 [-0.0154, +0.0077] | +0.0033 [-0.0071, +0.0132] |
| model_minus_tree | -0.0008 [-0.0104, +0.0089] | -0.0004 [-0.0073, +0.0066] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7577 [+0.7241, +0.7908] | +0.7958 [+0.7660, +0.8257] |
| persistence | +0.4778 [+0.4557, +0.5010] | +0.4998 [+0.4728, +0.5264] |
| linear | +0.7074 [+0.6831, +0.7322] | +0.7192 [+0.6948, +0.7445] |
| tree | +0.7605 [+0.7292, +0.7919] | +0.7787 [+0.7532, +0.8051] |
| null | +0.5464 [+0.5140, +0.5789] | +0.5962 [+0.5673, +0.6265] |
| positive_control | +0.6855 [+0.6786, +0.6927] | +0.6842 [+0.6780, +0.6914] |
| model_minus_persistence | +0.2799 [+0.2415, +0.3204] | +0.2960 [+0.2575, +0.3364] |
| model_minus_linear | +0.0503 [+0.0358, +0.0637] | +0.0766 [+0.0649, +0.0887] |
| model_minus_tree | -0.0028 [-0.0134, +0.0070] | +0.0171 [+0.0098, +0.0247] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.879; top-decile net -10.58 [-25.35, +4.09]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +61.43 | +51.43 |
| 2 | 51694 | +19.63 | +9.63 |
| 3 | 51694 | +8.46 | -1.54 |
| 4 | 51694 | +6.70 | -3.30 |
| 5 | 51694 | +7.39 | -2.61 |
| 6 | 51694 | +1.82 | -8.18 |
| 7 | 51694 | -5.46 | -15.46 |
| 8 | 51694 | -2.54 | -12.54 |
| 9 | 51694 | +1.51 | -8.48 |
| 10 | 51694 | -0.58 | -10.58 |

**late**: monotonicity -0.503; top-decile net -5.67 [-22.76, +10.95]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +16.91 | +6.91 |
| 2 | 60000 | +5.34 | -4.66 |
| 3 | 60000 | -4.68 | -14.68 |
| 4 | 60000 | -8.45 | -18.45 |
| 5 | 60000 | -11.22 | -21.23 |
| 6 | 60000 | -12.65 | -22.65 |
| 7 | 60000 | -11.38 | -21.38 |
| 8 | 60000 | -11.45 | -21.45 |
| 9 | 60000 | -8.69 | -18.69 |
| 10 | 60000 | +4.33 | -5.67 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4994 [+0.4688, +0.5275] | +0.5019 [+0.4795, +0.5254] |
| bbw_hi=True | +0.4786 [+0.4415, +0.5158] | +0.4916 [+0.4637, +0.5206] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4870 [+0.4549, +0.5154] | +0.4995 [+0.4757, +0.5246] |
| candidate=True | +0.4620 [+0.4075, +0.5188] | +0.4789 [+0.4258, +0.5332] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4822 [+0.4384, +0.5260] | +0.5027 [+0.4639, +0.5444] |
| pair=AVAX/USDT | +0.4698 [+0.4287, +0.5105] | +0.4982 [+0.4594, +0.5382] |
| pair=BCH/USDT | +0.4973 [+0.4549, +0.5372] | +0.5065 [+0.4721, +0.5414] |
| pair=DOT/USDT | +0.4769 [+0.4312, +0.5203] | +0.4985 [+0.4638, +0.5345] |
| pair=LINK/USDT | +0.4856 [+0.4426, +0.5303] | +0.5003 [+0.4633, +0.5406] |
| pair=LTC/USDT | +0.5020 [+0.4596, +0.5433] | +0.5085 [+0.4708, +0.5472] |
| pair=NEAR/USDT | +0.4722 [+0.4288, +0.5158] | +0.4986 [+0.4594, +0.5384] |
| pair=SOL/USDT | +0.4647 [+0.4193, +0.5105] | +0.4868 [+0.4488, +0.5265] |
| pair=XRP/USDT | +0.4802 [+0.4316, +0.5242] | +0.4913 [+0.4537, +0.5296] |
| pair=ZEC/USDT | +0.4907 [+0.4511, +0.5304] | +0.4979 [+0.4568, +0.5392] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4796 [+0.4375, +0.5211] | +0.4981 [+0.4657, +0.5301] |
| short_warmup=True | +0.4897 [+0.4366, +0.5412] | +0.4974 [+0.4529, +0.5403] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5071 [+0.4772, +0.5374] | +0.5052 [+0.4796, +0.5299] |
| volreg_on=True | +0.4687 [+0.4240, +0.5159] | +0.4844 [+0.4474, +0.5196] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 041_mt2d/f02 | +0.208610 | False | -0.005175 | unavailable | unavailable |
| 041_mt2d/f03 | +0.184202 | False | -0.005471 | unavailable | unavailable |
| 041_mt2d/f04 | +0.231062 | False | -0.008715 | unavailable | unavailable |
| 041_mt2d/f05 | +0.228515 | False | -0.003533 | unavailable | unavailable |
| 041_mt2d/f06 | +0.221805 | False | -0.004623 | unavailable | unavailable |
| 041_mt2d/f07 | +0.248145 | False | -0.010547 | unavailable | unavailable |
| 041_mt2d/f08 | +0.227640 | False | -0.004458 | unavailable | unavailable |
| 041_mt2d/f09 | +0.248146 | False | -0.000387 | unavailable | unavailable |
| 041_mt2d/f10 | +0.248730 | False | +0.002352 | unavailable | unavailable |
| 041_mt2d/f11 | +0.252564 | False | -0.003200 | unavailable | unavailable |
| 041_mt2d/f12 | +0.257930 | False | -0.004162 | unavailable | unavailable |
| 041_mt2d/f13 | +0.255221 | False | +0.002764 | unavailable | unavailable |
| 041_mt2d/f14 | +0.252220 | False | -0.006481 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnmt2@2
- plan sha f870799d5c31d6a4; commit 8e0fcb55; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

