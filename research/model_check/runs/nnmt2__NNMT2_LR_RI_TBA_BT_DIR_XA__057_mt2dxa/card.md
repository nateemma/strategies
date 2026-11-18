# Model card: nnmt2 / NNMT2_LR_RI_TBA_BT_DIR_XA / plan 057_mt2dxa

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
- replay agreement: 057_mt2dxa/f02 pass (3465 bars, max diff +0.00000000), 057_mt2dxa/f03 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f04 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f05 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f06 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f07 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f08 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f09 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f10 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f11 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f12 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f13 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2dxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2dxa/f02 0.314, 057_mt2dxa/f03 0.326, 057_mt2dxa/f04 0.326, 057_mt2dxa/f05 0.326, 057_mt2dxa/f06 0.326, 057_mt2dxa/f07 0.326, 057_mt2dxa/f08 0.326, 057_mt2dxa/f09 0.326, 057_mt2dxa/f10 0.326, 057_mt2dxa/f11 0.326, 057_mt2dxa/f12 0.326, 057_mt2dxa/f13 0.326, 057_mt2dxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5164 [+0.5018, +0.5323] | +0.5277 [+0.5139, +0.5420] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5221 [+0.5105, +0.5348] | +0.5285 [+0.5173, +0.5402] |
| tree | +0.5250 [+0.5111, +0.5398] | +0.5266 [+0.5162, +0.5373] |
| null | +0.5043 [+0.4894, +0.5203] | +0.5022 [+0.4890, +0.5155] |
| positive_control | +0.5976 [+0.5911, +0.6043] | +0.5919 [+0.5866, +0.5974] |
| model_minus_persistence | +0.0307 [+0.0017, +0.0583] | +0.0464 [+0.0170, +0.0772] |
| model_minus_linear | -0.0057 [-0.0168, +0.0068] | -0.0008 [-0.0110, +0.0098] |
| model_minus_tree | -0.0086 [-0.0195, +0.0024] | +0.0011 [-0.0089, +0.0111] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5631 [+0.5487, +0.5778] | +0.5851 [+0.5714, +0.5992] |
| persistence | +0.4860 [+0.4626, +0.5112] | +0.4748 [+0.4482, +0.4999] |
| linear | +0.5734 [+0.5621, +0.5850] | +0.5899 [+0.5792, +0.6011] |
| tree | +0.5724 [+0.5594, +0.5865] | +0.5874 [+0.5773, +0.5979] |
| null | +0.5024 [+0.4878, +0.5172] | +0.4996 [+0.4863, +0.5124] |
| positive_control | +0.6825 [+0.6765, +0.6888] | +0.6813 [+0.6764, +0.6864] |
| model_minus_persistence | +0.0770 [+0.0472, +0.1050] | +0.1103 [+0.0814, +0.1405] |
| model_minus_linear | -0.0103 [-0.0219, +0.0020] | -0.0048 [-0.0150, +0.0050] |
| model_minus_tree | -0.0093 [-0.0199, +0.0024] | -0.0022 [-0.0121, +0.0073] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.964; top-decile net +22.42 [+4.46, +39.39]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -1.51 | -11.52 |
| 2 | 51694 | -5.38 | -15.38 |
| 3 | 51694 | -3.06 | -13.06 |
| 4 | 51694 | +2.89 | -7.11 |
| 5 | 51694 | +6.00 | -4.00 |
| 6 | 51694 | +11.59 | +1.59 |
| 7 | 51694 | +14.08 | +4.08 |
| 8 | 51694 | +18.19 | +8.19 |
| 9 | 51694 | +23.15 | +13.15 |
| 10 | 51694 | +32.42 | +22.42 |

**late**: monotonicity +1.000; top-decile net +27.09 [+5.60, +48.09]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -34.76 | -44.76 |
| 2 | 60000 | -20.30 | -30.30 |
| 3 | 60000 | -11.53 | -21.53 |
| 4 | 60000 | -9.82 | -19.82 |
| 5 | 60000 | -7.23 | -17.23 |
| 6 | 60000 | -5.65 | -15.65 |
| 7 | 60000 | -0.76 | -10.76 |
| 8 | 60000 | +1.61 | -8.39 |
| 9 | 60000 | +9.41 | -0.59 |
| 10 | 60000 | +37.09 | +27.09 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5135 [+0.4998, +0.5276] | +0.5266 [+0.5140, +0.5396] |
| bbw_hi=True | +0.5149 [+0.4955, +0.5356] | +0.5289 [+0.5109, +0.5480] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5148 [+0.5005, +0.5305] | +0.5280 [+0.5143, +0.5424] |
| candidate=True | +0.5171 [+0.4856, +0.5486] | +0.5093 [+0.4687, +0.5523] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5309 [+0.5100, +0.5511] | +0.5510 [+0.5301, +0.5713] |
| pair=AVAX/USDT | +0.5065 [+0.4833, +0.5311] | +0.5108 [+0.4895, +0.5325] |
| pair=BCH/USDT | +0.5197 [+0.4974, +0.5435] | +0.5443 [+0.5253, +0.5647] |
| pair=DOT/USDT | +0.5090 [+0.4857, +0.5320] | +0.5322 [+0.5132, +0.5515] |
| pair=LINK/USDT | +0.4960 [+0.4718, +0.5208] | +0.5101 [+0.4887, +0.5320] |
| pair=LTC/USDT | +0.5003 [+0.4749, +0.5263] | +0.5141 [+0.4938, +0.5352] |
| pair=NEAR/USDT | +0.5074 [+0.4842, +0.5323] | +0.5526 [+0.5320, +0.5731] |
| pair=SOL/USDT | +0.5147 [+0.4889, +0.5406] | +0.5023 [+0.4790, +0.5263] |
| pair=XRP/USDT | +0.5269 [+0.5022, +0.5511] | +0.5121 [+0.4892, +0.5351] |
| pair=ZEC/USDT | +0.5556 [+0.5335, +0.5774] | +0.5384 [+0.5134, +0.5632] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5196 [+0.5026, +0.5392] | +0.5255 [+0.5082, +0.5431] |
| short_warmup=True | +0.5094 [+0.4816, +0.5379] | +0.5321 [+0.5089, +0.5556] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5147 [+0.4983, +0.5316] | +0.5299 [+0.5159, +0.5443] |
| volreg_on=True | +0.5119 [+0.4908, +0.5341] | +0.5254 [+0.5020, +0.5505] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2dxa/f02 | +0.069555 | False | +0.002281 | unavailable | unavailable |
| 057_mt2dxa/f03 | +0.086511 | False | +0.010113 | unavailable | unavailable |
| 057_mt2dxa/f04 | +0.082443 | False | +0.009918 | unavailable | unavailable |
| 057_mt2dxa/f05 | +0.062576 | False | +0.015072 | unavailable | unavailable |
| 057_mt2dxa/f06 | +0.052054 | False | +0.042198 | unavailable | unavailable |
| 057_mt2dxa/f07 | +0.054540 | False | +0.034967 | unavailable | unavailable |
| 057_mt2dxa/f08 | +0.050797 | False | +0.013394 | unavailable | unavailable |
| 057_mt2dxa/f09 | +0.087689 | False | +0.028391 | unavailable | unavailable |
| 057_mt2dxa/f10 | +0.087222 | False | +0.020834 | unavailable | unavailable |
| 057_mt2dxa/f11 | +0.070566 | False | +0.032430 | unavailable | unavailable |
| 057_mt2dxa/f12 | +0.081603 | False | +0.032873 | unavailable | unavailable |
| 057_mt2dxa/f13 | +0.083032 | False | +0.008002 | unavailable | unavailable |
| 057_mt2dxa/f14 | +0.076799 | False | +0.029799 | unavailable | unavailable |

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
- replay agreement: 057_mt2dxa/f02 pass (3465 bars, max diff +0.00000000), 057_mt2dxa/f03 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f04 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f05 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f06 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f07 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f08 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f09 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f10 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f11 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f12 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f13 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2dxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2dxa/f02 0.314, 057_mt2dxa/f03 0.326, 057_mt2dxa/f04 0.326, 057_mt2dxa/f05 0.326, 057_mt2dxa/f06 0.326, 057_mt2dxa/f07 0.326, 057_mt2dxa/f08 0.326, 057_mt2dxa/f09 0.326, 057_mt2dxa/f10 0.326, 057_mt2dxa/f11 0.326, 057_mt2dxa/f12 0.326, 057_mt2dxa/f13 0.326, 057_mt2dxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5105 [+0.4784, +0.5432] | +0.4947 [+0.4655, +0.5242] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5166 [+0.4896, +0.5444] | +0.4974 [+0.4729, +0.5212] |
| tree | +0.5103 [+0.4823, +0.5388] | +0.5028 [+0.4758, +0.5291] |
| null | +0.4988 [+0.4694, +0.5285] | +0.4944 [+0.4659, +0.5228] |
| positive_control | +0.5123 [+0.5052, +0.5195] | +0.5097 [+0.5034, +0.5159] |
| model_minus_persistence | +0.0248 [-0.0176, +0.0686] | +0.0133 [-0.0298, +0.0571] |
| model_minus_linear | -0.0060 [-0.0253, +0.0122] | -0.0027 [-0.0205, +0.0150] |
| model_minus_tree | +0.0002 [-0.0352, +0.0354] | -0.0081 [-0.0337, +0.0173] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9306 [+0.9226, +0.9390] | +0.9223 [+0.9149, +0.9298] |
| persistence | +0.4970 [+0.4722, +0.5227] | +0.4756 [+0.4533, +0.4972] |
| linear | +0.9081 [+0.8995, +0.9170] | +0.9036 [+0.8962, +0.9111] |
| tree | +0.9339 [+0.9260, +0.9421] | +0.9260 [+0.9191, +0.9333] |
| null | +0.5708 [+0.5496, +0.5923] | +0.6004 [+0.5804, +0.6189] |
| positive_control | +0.7544 [+0.7508, +0.7579] | +0.7555 [+0.7524, +0.7585] |
| model_minus_persistence | +0.4336 [+0.4061, +0.4607] | +0.4467 [+0.4214, +0.4730] |
| model_minus_linear | +0.0224 [+0.0179, +0.0271] | +0.0187 [+0.0145, +0.0230] |
| model_minus_tree | -0.0034 [-0.0077, +0.0008] | -0.0037 [-0.0069, -0.0008] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.709; top-decile net +32.98 [+7.34, +58.14]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +4.26 | -5.74 |
| 2 | 51694 | -2.43 | -12.43 |
| 3 | 51694 | +0.95 | -9.05 |
| 4 | 51694 | -2.65 | -12.65 |
| 5 | 51694 | -1.87 | -11.87 |
| 6 | 51694 | -1.97 | -11.97 |
| 7 | 51694 | +7.87 | -2.13 |
| 8 | 51694 | +19.81 | +9.81 |
| 9 | 51694 | +31.41 | +21.41 |
| 10 | 51694 | +42.98 | +32.98 |

**late**: monotonicity +0.345; top-decile net +4.92 [-24.43, +34.25]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60002 | -4.12 | -14.12 |
| 2 | 59998 | -0.75 | -10.75 |
| 3 | 60000 | -6.10 | -16.10 |
| 4 | 60000 | -6.49 | -16.49 |
| 5 | 60000 | -12.79 | -22.80 |
| 6 | 60001 | -12.69 | -22.69 |
| 7 | 59999 | -15.28 | -25.28 |
| 8 | 60001 | -0.30 | -10.30 |
| 9 | 59999 | +1.67 | -8.33 |
| 10 | 60000 | +14.92 | +4.92 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4862 [+0.4466, +0.5284] | +0.4837 [+0.4401, +0.5288] |
| bbw_hi=True | +0.5146 [+0.4802, +0.5492] | +0.5040 [+0.4742, +0.5320] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5061 [+0.4768, +0.5367] | +0.4921 [+0.4658, +0.5188] |
| candidate=True | +0.5007 [+0.4665, +0.5329] | +0.4993 [+0.4575, +0.5378] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5111 [+0.4684, +0.5541] | +0.4914 [+0.4586, +0.5251] |
| pair=AVAX/USDT | +0.5223 [+0.4814, +0.5624] | +0.4932 [+0.4578, +0.5284] |
| pair=BCH/USDT | +0.4977 [+0.4567, +0.5419] | +0.5032 [+0.4653, +0.5397] |
| pair=DOT/USDT | +0.5089 [+0.4665, +0.5515] | +0.4883 [+0.4526, +0.5232] |
| pair=LINK/USDT | +0.5105 [+0.4721, +0.5509] | +0.4866 [+0.4514, +0.5215] |
| pair=LTC/USDT | +0.5013 [+0.4557, +0.5453] | +0.4973 [+0.4592, +0.5389] |
| pair=NEAR/USDT | +0.5171 [+0.4767, +0.5576] | +0.4946 [+0.4599, +0.5282] |
| pair=SOL/USDT | +0.5296 [+0.4903, +0.5692] | +0.4924 [+0.4566, +0.5292] |
| pair=XRP/USDT | +0.5189 [+0.4720, +0.5658] | +0.4938 [+0.4560, +0.5342] |
| pair=ZEC/USDT | +0.5135 [+0.4782, +0.5489] | +0.5109 [+0.4766, +0.5474] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5114 [+0.4709, +0.5518] | +0.4968 [+0.4620, +0.5322] |
| short_warmup=True | +0.5086 [+0.4569, +0.5617] | +0.4908 [+0.4419, +0.5425] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4845 [+0.4489, +0.5200] | +0.4819 [+0.4476, +0.5157] |
| volreg_on=True | +0.5285 [+0.4862, +0.5720] | +0.5140 [+0.4768, +0.5526] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2dxa/f02 | +0.255991 | False | +0.003145 | unavailable | unavailable |
| 057_mt2dxa/f03 | +0.320200 | False | +0.004683 | unavailable | unavailable |
| 057_mt2dxa/f04 | +0.353897 | False | +0.005578 | unavailable | unavailable |
| 057_mt2dxa/f05 | +0.327540 | False | +0.003010 | unavailable | unavailable |
| 057_mt2dxa/f06 | +0.342921 | False | +0.003589 | unavailable | unavailable |
| 057_mt2dxa/f07 | +0.373237 | False | +0.006988 | unavailable | unavailable |
| 057_mt2dxa/f08 | +0.376181 | False | +0.000182 | unavailable | unavailable |
| 057_mt2dxa/f09 | +0.342614 | False | +0.001983 | unavailable | unavailable |
| 057_mt2dxa/f10 | +0.323990 | False | -0.001594 | unavailable | unavailable |
| 057_mt2dxa/f11 | +0.368714 | False | +0.004798 | unavailable | unavailable |
| 057_mt2dxa/f12 | +0.351353 | False | +0.002841 | unavailable | unavailable |
| 057_mt2dxa/f13 | +0.312175 | False | -0.002614 | unavailable | unavailable |
| 057_mt2dxa/f14 | +0.284450 | False | +0.004845 | unavailable | unavailable |

## Verdict (vx16): **REFUSED_INSTRUMENT**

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
- replay agreement: 057_mt2dxa/f02 pass (3465 bars, max diff +0.00000000), 057_mt2dxa/f03 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f04 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f05 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f06 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f07 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f08 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f09 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f10 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f11 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f12 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f13 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2dxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2dxa/f02 0.314, 057_mt2dxa/f03 0.326, 057_mt2dxa/f04 0.326, 057_mt2dxa/f05 0.326, 057_mt2dxa/f06 0.326, 057_mt2dxa/f07 0.326, 057_mt2dxa/f08 0.326, 057_mt2dxa/f09 0.326, 057_mt2dxa/f10 0.326, 057_mt2dxa/f11 0.326, 057_mt2dxa/f12 0.326, 057_mt2dxa/f13 0.326, 057_mt2dxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4854 [+0.4541, +0.5164] | +0.5004 [+0.4757, +0.5253] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4844 [+0.4566, +0.5097] | +0.4887 [+0.4645, +0.5132] |
| tree | +0.4819 [+0.4518, +0.5101] | +0.4972 [+0.4746, +0.5207] |
| null | +0.4898 [+0.4607, +0.5179] | +0.4996 [+0.4750, +0.5237] |
| positive_control | +0.4996 [+0.4951, +0.5042] | +0.5001 [+0.4965, +0.5037] |
| model_minus_persistence | -0.0003 [-0.0387, +0.0384] | +0.0191 [-0.0155, +0.0534] |
| model_minus_linear | +0.0010 [-0.0163, +0.0174] | +0.0118 [-0.0003, +0.0233] |
| model_minus_tree | +0.0035 [-0.0056, +0.0131] | +0.0033 [-0.0043, +0.0110] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7034 [+0.6754, +0.7317] | +0.7118 [+0.6878, +0.7367] |
| persistence | +0.4913 [+0.4702, +0.5119] | +0.4944 [+0.4693, +0.5178] |
| linear | +0.6475 [+0.6254, +0.6690] | +0.6502 [+0.6270, +0.6717] |
| tree | +0.6976 [+0.6718, +0.7241] | +0.7006 [+0.6777, +0.7217] |
| null | +0.5490 [+0.5205, +0.5774] | +0.5849 [+0.5602, +0.6106] |
| positive_control | +0.6837 [+0.6799, +0.6879] | +0.6818 [+0.6785, +0.6853] |
| model_minus_persistence | +0.2122 [+0.1773, +0.2483] | +0.2174 [+0.1844, +0.2521] |
| model_minus_linear | +0.0559 [+0.0392, +0.0729] | +0.0617 [+0.0484, +0.0745] |
| model_minus_tree | +0.0058 [-0.0040, +0.0150] | +0.0112 [+0.0027, +0.0195] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.830; top-decile net -6.46 [-21.56, +8.54]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +55.81 | +45.81 |
| 2 | 51694 | +21.98 | +11.98 |
| 3 | 51694 | +4.35 | -5.65 |
| 4 | 51694 | +5.24 | -4.76 |
| 5 | 51694 | +6.92 | -3.08 |
| 6 | 51695 | +4.22 | -5.78 |
| 7 | 51693 | -1.64 | -11.64 |
| 8 | 51694 | -1.56 | -11.56 |
| 9 | 51694 | -0.49 | -10.49 |
| 10 | 51694 | +3.54 | -6.46 |

**late**: monotonicity -0.285; top-decile net +0.07 [-17.43, +17.24]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60001 | +14.81 | +4.81 |
| 2 | 59999 | -1.51 | -11.51 |
| 3 | 60000 | -6.91 | -16.91 |
| 4 | 60000 | -6.12 | -16.12 |
| 5 | 60000 | -10.04 | -20.04 |
| 6 | 60000 | -12.75 | -22.75 |
| 7 | 60000 | -13.69 | -23.69 |
| 8 | 60000 | -9.61 | -19.61 |
| 9 | 60000 | -6.21 | -16.20 |
| 10 | 60000 | +10.07 | +0.07 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5008 [+0.4720, +0.5290] | +0.5058 [+0.4820, +0.5298] |
| bbw_hi=True | +0.4821 [+0.4482, +0.5177] | +0.4944 [+0.4691, +0.5208] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4891 [+0.4591, +0.5179] | +0.5020 [+0.4786, +0.5252] |
| candidate=True | +0.4672 [+0.3994, +0.5404] | +0.4908 [+0.4455, +0.5388] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4884 [+0.4458, +0.5315] | +0.5071 [+0.4688, +0.5477] |
| pair=AVAX/USDT | +0.4705 [+0.4292, +0.5123] | +0.4998 [+0.4638, +0.5370] |
| pair=BCH/USDT | +0.4948 [+0.4537, +0.5323] | +0.5026 [+0.4683, +0.5374] |
| pair=DOT/USDT | +0.4830 [+0.4396, +0.5265] | +0.5018 [+0.4674, +0.5372] |
| pair=LINK/USDT | +0.4877 [+0.4484, +0.5296] | +0.4959 [+0.4604, +0.5338] |
| pair=LTC/USDT | +0.5039 [+0.4636, +0.5425] | +0.5088 [+0.4732, +0.5451] |
| pair=NEAR/USDT | +0.4805 [+0.4356, +0.5242] | +0.5053 [+0.4678, +0.5441] |
| pair=SOL/USDT | +0.4637 [+0.4219, +0.5079] | +0.4875 [+0.4528, +0.5240] |
| pair=XRP/USDT | +0.4809 [+0.4357, +0.5228] | +0.4938 [+0.4602, +0.5287] |
| pair=ZEC/USDT | +0.5003 [+0.4629, +0.5414] | +0.5076 [+0.4667, +0.5469] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4830 [+0.4429, +0.5226] | +0.5000 [+0.4695, +0.5303] |
| short_warmup=True | +0.4911 [+0.4404, +0.5392] | +0.5007 [+0.4571, +0.5420] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5099 [+0.4785, +0.5402] | +0.5080 [+0.4827, +0.5335] |
| volreg_on=True | +0.4712 [+0.4301, +0.5144] | +0.4881 [+0.4531, +0.5209] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2dxa/f02 | +0.171557 | False | -0.006320 | unavailable | unavailable |
| 057_mt2dxa/f03 | +0.150598 | False | -0.007540 | unavailable | unavailable |
| 057_mt2dxa/f04 | +0.144133 | False | -0.010326 | unavailable | unavailable |
| 057_mt2dxa/f05 | +0.140717 | False | -0.004959 | unavailable | unavailable |
| 057_mt2dxa/f06 | +0.131992 | False | -0.005592 | unavailable | unavailable |
| 057_mt2dxa/f07 | +0.144134 | False | -0.017104 | unavailable | unavailable |
| 057_mt2dxa/f08 | +0.125193 | False | -0.006844 | unavailable | unavailable |
| 057_mt2dxa/f09 | +0.146393 | False | +0.002748 | unavailable | unavailable |
| 057_mt2dxa/f10 | +0.193629 | False | +0.004043 | unavailable | unavailable |
| 057_mt2dxa/f11 | +0.191817 | False | -0.002366 | unavailable | unavailable |
| 057_mt2dxa/f12 | +0.193843 | False | -0.005098 | unavailable | unavailable |
| 057_mt2dxa/f13 | +0.189401 | False | +0.004211 | unavailable | unavailable |
| 057_mt2dxa/f14 | +0.189017 | False | -0.007110 | unavailable | unavailable |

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
- replay agreement: 057_mt2dxa/f02 pass (3465 bars, max diff +0.00000000), 057_mt2dxa/f03 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f04 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f05 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f06 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f07 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f08 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f09 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f10 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f11 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f12 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f13 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2dxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2dxa/f02 0.314, 057_mt2dxa/f03 0.326, 057_mt2dxa/f04 0.326, 057_mt2dxa/f05 0.326, 057_mt2dxa/f06 0.326, 057_mt2dxa/f07 0.326, 057_mt2dxa/f08 0.326, 057_mt2dxa/f09 0.326, 057_mt2dxa/f10 0.326, 057_mt2dxa/f11 0.326, 057_mt2dxa/f12 0.326, 057_mt2dxa/f13 0.326, 057_mt2dxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4837 [+0.4491, +0.5168] | +0.4971 [+0.4700, +0.5245] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4820 [+0.4505, +0.5115] | +0.4917 [+0.4648, +0.5188] |
| tree | +0.4825 [+0.4494, +0.5145] | +0.4971 [+0.4711, +0.5236] |
| null | +0.4891 [+0.4579, +0.5186] | +0.4980 [+0.4712, +0.5239] |
| positive_control | +0.4988 [+0.4906, +0.5068] | +0.5009 [+0.4936, +0.5081] |
| model_minus_persistence | -0.0021 [-0.0437, +0.0392] | +0.0158 [-0.0211, +0.0522] |
| model_minus_linear | +0.0016 [-0.0100, +0.0130] | +0.0054 [-0.0044, +0.0152] |
| model_minus_tree | +0.0012 [-0.0067, +0.0091] | +0.0000 [-0.0062, +0.0069] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7841 [+0.7484, +0.8198] | +0.8113 [+0.7804, +0.8425] |
| persistence | +0.4851 [+0.4627, +0.5080] | +0.5025 [+0.4755, +0.5292] |
| linear | +0.7360 [+0.7055, +0.7661] | +0.7413 [+0.7094, +0.7726] |
| tree | +0.7810 [+0.7439, +0.8165] | +0.7972 [+0.7649, +0.8296] |
| null | +0.5456 [+0.5107, +0.5795] | +0.5849 [+0.5545, +0.6159] |
| positive_control | +0.6845 [+0.6768, +0.6929] | +0.6845 [+0.6768, +0.6927] |
| model_minus_persistence | +0.2990 [+0.2581, +0.3406] | +0.3088 [+0.2702, +0.3512] |
| model_minus_linear | +0.0481 [+0.0346, +0.0618] | +0.0699 [+0.0590, +0.0815] |
| model_minus_tree | +0.0031 [-0.0053, +0.0112] | +0.0141 [+0.0065, +0.0218] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.830; top-decile net -6.83 [-21.61, +7.91]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +54.89 | +44.89 |
| 2 | 51694 | +22.30 | +12.30 |
| 3 | 51694 | +13.04 | +3.04 |
| 4 | 51694 | +4.29 | -5.71 |
| 5 | 51694 | +5.85 | -4.15 |
| 6 | 51694 | +0.60 | -9.40 |
| 7 | 51694 | -1.27 | -11.27 |
| 8 | 51694 | -3.84 | -13.84 |
| 9 | 51694 | -0.67 | -10.66 |
| 10 | 51694 | +3.17 | -6.83 |

**late**: monotonicity -0.321; top-decile net -6.41 [-24.02, +10.56]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +20.21 | +10.21 |
| 2 | 60000 | +8.43 | -1.57 |
| 3 | 60000 | -6.55 | -16.55 |
| 4 | 60000 | -10.51 | -20.50 |
| 5 | 60000 | -17.30 | -27.30 |
| 6 | 60000 | -13.59 | -23.59 |
| 7 | 60000 | -10.86 | -20.86 |
| 8 | 60000 | -7.31 | -17.31 |
| 9 | 60000 | -8.06 | -18.07 |
| 10 | 60000 | +3.59 | -6.41 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4992 [+0.4687, +0.5283] | +0.5020 [+0.4783, +0.5268] |
| bbw_hi=True | +0.4811 [+0.4438, +0.5184] | +0.4893 [+0.4605, +0.5193] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4876 [+0.4550, +0.5174] | +0.4991 [+0.4734, +0.5249] |
| candidate=True | +0.4612 [+0.3902, +0.5337] | +0.4782 [+0.4269, +0.5301] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4859 [+0.4407, +0.5305] | +0.5017 [+0.4628, +0.5440] |
| pair=AVAX/USDT | +0.4664 [+0.4238, +0.5102] | +0.4961 [+0.4569, +0.5372] |
| pair=BCH/USDT | +0.4959 [+0.4526, +0.5360] | +0.5031 [+0.4675, +0.5397] |
| pair=DOT/USDT | +0.4781 [+0.4316, +0.5237] | +0.4992 [+0.4632, +0.5368] |
| pair=LINK/USDT | +0.4867 [+0.4438, +0.5313] | +0.5005 [+0.4624, +0.5412] |
| pair=LTC/USDT | +0.5040 [+0.4604, +0.5473] | +0.5067 [+0.4696, +0.5456] |
| pair=NEAR/USDT | +0.4760 [+0.4294, +0.5215] | +0.5002 [+0.4597, +0.5412] |
| pair=SOL/USDT | +0.4657 [+0.4209, +0.5127] | +0.4849 [+0.4464, +0.5253] |
| pair=XRP/USDT | +0.4804 [+0.4317, +0.5258] | +0.4889 [+0.4504, +0.5285] |
| pair=ZEC/USDT | +0.4942 [+0.4535, +0.5340] | +0.4949 [+0.4525, +0.5358] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4802 [+0.4375, +0.5230] | +0.4978 [+0.4641, +0.5320] |
| short_warmup=True | +0.4917 [+0.4408, +0.5412] | +0.4952 [+0.4490, +0.5401] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5084 [+0.4780, +0.5389] | +0.5044 [+0.4776, +0.5313] |
| volreg_on=True | +0.4700 [+0.4256, +0.5164] | +0.4832 [+0.4452, +0.5203] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2dxa/f02 | +0.237144 | False | -0.003877 | unavailable | unavailable |
| 057_mt2dxa/f03 | +0.221087 | False | -0.005669 | unavailable | unavailable |
| 057_mt2dxa/f04 | +0.262250 | False | -0.004607 | unavailable | unavailable |
| 057_mt2dxa/f05 | +0.247490 | False | -0.003288 | unavailable | unavailable |
| 057_mt2dxa/f06 | +0.243647 | False | -0.004440 | unavailable | unavailable |
| 057_mt2dxa/f07 | +0.253971 | False | -0.010628 | unavailable | unavailable |
| 057_mt2dxa/f08 | +0.236053 | False | -0.003025 | unavailable | unavailable |
| 057_mt2dxa/f09 | +0.261797 | False | -0.000877 | unavailable | unavailable |
| 057_mt2dxa/f10 | +0.265698 | False | +0.001814 | unavailable | unavailable |
| 057_mt2dxa/f11 | +0.265544 | False | -0.004013 | unavailable | unavailable |
| 057_mt2dxa/f12 | +0.267985 | False | -0.003677 | unavailable | unavailable |
| 057_mt2dxa/f13 | +0.265028 | False | +0.002067 | unavailable | unavailable |
| 057_mt2dxa/f14 | +0.259747 | False | -0.006454 | unavailable | unavailable |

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
- replay agreement: 057_mt2dxa/f02 pass (3465 bars, max diff +0.00000000), 057_mt2dxa/f03 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f04 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f05 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f06 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f07 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f08 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f09 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f10 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f11 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f12 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f13 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2dxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2dxa/f02 0.314, 057_mt2dxa/f03 0.326, 057_mt2dxa/f04 0.326, 057_mt2dxa/f05 0.326, 057_mt2dxa/f06 0.326, 057_mt2dxa/f07 0.326, 057_mt2dxa/f08 0.326, 057_mt2dxa/f09 0.326, 057_mt2dxa/f10 0.326, 057_mt2dxa/f11 0.326, 057_mt2dxa/f12 0.326, 057_mt2dxa/f13 0.326, 057_mt2dxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4819 [+0.4480, +0.5138] | +0.4985 [+0.4736, +0.5239] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4838 [+0.4556, +0.5107] | +0.4910 [+0.4665, +0.5153] |
| tree | +0.4833 [+0.4530, +0.5127] | +0.4970 [+0.4738, +0.5206] |
| null | +0.4888 [+0.4584, +0.5176] | +0.4980 [+0.4732, +0.5224] |
| positive_control | +0.4997 [+0.4934, +0.5061] | +0.5011 [+0.4962, +0.5064] |
| model_minus_persistence | -0.0038 [-0.0447, +0.0358] | +0.0172 [-0.0176, +0.0523] |
| model_minus_linear | -0.0019 [-0.0175, +0.0132] | +0.0075 [-0.0031, +0.0179] |
| model_minus_tree | -0.0014 [-0.0102, +0.0077] | +0.0016 [-0.0049, +0.0080] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7497 [+0.7174, +0.7816] | +0.7809 [+0.7526, +0.8095] |
| persistence | +0.4905 [+0.4688, +0.5130] | +0.5006 [+0.4732, +0.5260] |
| linear | +0.6967 [+0.6726, +0.7207] | +0.7144 [+0.6878, +0.7397] |
| tree | +0.7487 [+0.7192, +0.7785] | +0.7707 [+0.7449, +0.7964] |
| null | +0.5609 [+0.5294, +0.5928] | +0.6078 [+0.5802, +0.6368] |
| positive_control | +0.6853 [+0.6799, +0.6912] | +0.6836 [+0.6788, +0.6889] |
| model_minus_persistence | +0.2592 [+0.2213, +0.2983] | +0.2803 [+0.2440, +0.3185] |
| model_minus_linear | +0.0530 [+0.0376, +0.0680] | +0.0665 [+0.0546, +0.0779] |
| model_minus_tree | +0.0010 [-0.0073, +0.0093] | +0.0102 [+0.0029, +0.0172] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.855; top-decile net -7.64 [-22.20, +7.36]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +61.90 | +51.90 |
| 2 | 51694 | +24.47 | +14.47 |
| 3 | 51694 | +5.51 | -4.49 |
| 4 | 51694 | +4.12 | -5.88 |
| 5 | 51694 | +5.08 | -4.92 |
| 6 | 51694 | -0.27 | -10.27 |
| 7 | 51694 | -0.96 | -10.96 |
| 8 | 51694 | -2.31 | -12.31 |
| 9 | 51694 | -1.53 | -11.53 |
| 10 | 51694 | +2.36 | -7.64 |

**late**: monotonicity -0.394; top-decile net -3.64 [-21.45, +13.50]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +10.95 | +0.95 |
| 2 | 60000 | +3.69 | -6.31 |
| 3 | 60000 | -5.83 | -15.83 |
| 4 | 60000 | -4.64 | -14.64 |
| 5 | 60000 | -8.94 | -18.94 |
| 6 | 60000 | -12.87 | -22.87 |
| 7 | 60000 | -15.25 | -25.25 |
| 8 | 60001 | -9.55 | -19.55 |
| 9 | 59999 | -5.86 | -15.86 |
| 10 | 60000 | +6.36 | -3.64 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4971 [+0.4671, +0.5259] | +0.5022 [+0.4802, +0.5252] |
| bbw_hi=True | +0.4786 [+0.4430, +0.5153] | +0.4930 [+0.4661, +0.5218] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4860 [+0.4547, +0.5154] | +0.5002 [+0.4765, +0.5237] |
| candidate=True | +0.4504 [+0.3783, +0.5276] | +0.4887 [+0.4389, +0.5393] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4823 [+0.4389, +0.5255] | +0.5047 [+0.4662, +0.5462] |
| pair=AVAX/USDT | +0.4661 [+0.4250, +0.5092] | +0.4977 [+0.4605, +0.5372] |
| pair=BCH/USDT | +0.4927 [+0.4506, +0.5312] | +0.5047 [+0.4697, +0.5401] |
| pair=DOT/USDT | +0.4784 [+0.4333, +0.5219] | +0.4997 [+0.4654, +0.5345] |
| pair=LINK/USDT | +0.4823 [+0.4414, +0.5263] | +0.4955 [+0.4588, +0.5348] |
| pair=LTC/USDT | +0.5027 [+0.4612, +0.5429] | +0.5058 [+0.4703, +0.5425] |
| pair=NEAR/USDT | +0.4751 [+0.4302, +0.5189] | +0.4996 [+0.4608, +0.5382] |
| pair=SOL/USDT | +0.4630 [+0.4206, +0.5076] | +0.4876 [+0.4510, +0.5253] |
| pair=XRP/USDT | +0.4776 [+0.4303, +0.5221] | +0.4918 [+0.4562, +0.5284] |
| pair=ZEC/USDT | +0.4975 [+0.4597, +0.5382] | +0.5044 [+0.4631, +0.5431] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4788 [+0.4370, +0.5205] | +0.4990 [+0.4673, +0.5299] |
| short_warmup=True | +0.4889 [+0.4384, +0.5380] | +0.4972 [+0.4534, +0.5395] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5066 [+0.4758, +0.5373] | +0.5058 [+0.4804, +0.5306] |
| volreg_on=True | +0.4675 [+0.4244, +0.5125] | +0.4855 [+0.4494, +0.5199] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2dxa/f02 | +0.209242 | False | -0.004635 | unavailable | unavailable |
| 057_mt2dxa/f03 | +0.190099 | False | -0.005968 | unavailable | unavailable |
| 057_mt2dxa/f04 | +0.183916 | False | -0.008970 | unavailable | unavailable |
| 057_mt2dxa/f05 | +0.221170 | False | -0.003744 | unavailable | unavailable |
| 057_mt2dxa/f06 | +0.213881 | False | -0.004329 | unavailable | unavailable |
| 057_mt2dxa/f07 | +0.223780 | False | -0.013040 | unavailable | unavailable |
| 057_mt2dxa/f08 | +0.200436 | False | -0.003058 | unavailable | unavailable |
| 057_mt2dxa/f09 | +0.236876 | False | +0.001374 | unavailable | unavailable |
| 057_mt2dxa/f10 | +0.240005 | False | +0.002334 | unavailable | unavailable |
| 057_mt2dxa/f11 | +0.240094 | False | -0.003012 | unavailable | unavailable |
| 057_mt2dxa/f12 | +0.245493 | False | -0.003715 | unavailable | unavailable |
| 057_mt2dxa/f13 | +0.237775 | False | +0.002877 | unavailable | unavailable |
| 057_mt2dxa/f14 | +0.238204 | False | -0.005630 | unavailable | unavailable |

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
- replay agreement: 057_mt2dxa/f02 pass (3465 bars, max diff +0.00000000), 057_mt2dxa/f03 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f04 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f05 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f06 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f07 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f08 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f09 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f10 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f11 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f12 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f13 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2dxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2dxa/f02 0.314, 057_mt2dxa/f03 0.326, 057_mt2dxa/f04 0.326, 057_mt2dxa/f05 0.326, 057_mt2dxa/f06 0.326, 057_mt2dxa/f07 0.326, 057_mt2dxa/f08 0.326, 057_mt2dxa/f09 0.326, 057_mt2dxa/f10 0.326, 057_mt2dxa/f11 0.326, 057_mt2dxa/f12 0.326, 057_mt2dxa/f13 0.326, 057_mt2dxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4898 [+0.4586, +0.5181] | +0.5028 [+0.4788, +0.5266] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4853 [+0.4583, +0.5099] | +0.4862 [+0.4626, +0.5101] |
| tree | +0.4816 [+0.4512, +0.5101] | +0.4967 [+0.4741, +0.5194] |
| null | +0.4932 [+0.4657, +0.5192] | +0.5012 [+0.4777, +0.5252] |
| positive_control | +0.4997 [+0.4960, +0.5033] | +0.5004 [+0.4974, +0.5034] |
| model_minus_persistence | +0.0041 [-0.0330, +0.0391] | +0.0214 [-0.0125, +0.0547] |
| model_minus_linear | +0.0045 [-0.0090, +0.0185] | +0.0166 [+0.0057, +0.0274] |
| model_minus_tree | +0.0083 [-0.0032, +0.0188] | +0.0061 [-0.0025, +0.0154] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6589 [+0.6347, +0.6822] | +0.6515 [+0.6301, +0.6728] |
| persistence | +0.4957 [+0.4751, +0.5165] | +0.4956 [+0.4720, +0.5180] |
| linear | +0.6094 [+0.5892, +0.6290] | +0.5997 [+0.5794, +0.6185] |
| tree | +0.6516 [+0.6271, +0.6766] | +0.6467 [+0.6267, +0.6645] |
| null | +0.5328 [+0.5073, +0.5581] | +0.5515 [+0.5293, +0.5743] |
| positive_control | +0.6841 [+0.6809, +0.6873] | +0.6824 [+0.6797, +0.6851] |
| model_minus_persistence | +0.1632 [+0.1327, +0.1945] | +0.1559 [+0.1278, +0.1864] |
| model_minus_linear | +0.0495 [+0.0369, +0.0621] | +0.0519 [+0.0406, +0.0629] |
| model_minus_tree | +0.0072 [-0.0037, +0.0180] | +0.0049 [-0.0041, +0.0143] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.915; top-decile net -9.73 [-24.70, +4.47]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +48.65 | +38.65 |
| 2 | 51694 | +19.30 | +9.30 |
| 3 | 51694 | +8.99 | -1.00 |
| 4 | 51694 | +9.96 | -0.04 |
| 5 | 51694 | +9.16 | -0.83 |
| 6 | 51694 | +4.10 | -5.90 |
| 7 | 51694 | +2.54 | -7.46 |
| 8 | 51694 | -4.69 | -14.69 |
| 9 | 51694 | +0.07 | -9.93 |
| 10 | 51694 | +0.27 | -9.73 |

**late**: monotonicity +0.030; top-decile net -5.57 [-23.27, +11.53]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +15.28 | +5.28 |
| 2 | 60000 | -6.75 | -16.75 |
| 3 | 60000 | -6.27 | -16.27 |
| 4 | 60000 | -8.69 | -18.69 |
| 5 | 60000 | -8.97 | -18.97 |
| 6 | 60000 | -10.63 | -20.63 |
| 7 | 60000 | -11.76 | -21.76 |
| 8 | 60000 | -3.92 | -13.92 |
| 9 | 60000 | -4.66 | -14.66 |
| 10 | 60000 | +4.43 | -5.57 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5090 [+0.4821, +0.5345] | +0.5090 [+0.4870, +0.5316] |
| bbw_hi=True | +0.4859 [+0.4539, +0.5190] | +0.4957 [+0.4701, +0.5216] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4930 [+0.4648, +0.5191] | +0.5042 [+0.4822, +0.5268] |
| candidate=True | +0.4884 [+0.4240, +0.5545] | +0.4924 [+0.4401, +0.5481] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4884 [+0.4480, +0.5280] | +0.5085 [+0.4731, +0.5462] |
| pair=AVAX/USDT | +0.4773 [+0.4383, +0.5171] | +0.5048 [+0.4706, +0.5399] |
| pair=BCH/USDT | +0.4993 [+0.4580, +0.5354] | +0.5064 [+0.4738, +0.5382] |
| pair=DOT/USDT | +0.4857 [+0.4440, +0.5282] | +0.5029 [+0.4715, +0.5369] |
| pair=LINK/USDT | +0.4895 [+0.4511, +0.5291] | +0.4974 [+0.4628, +0.5339] |
| pair=LTC/USDT | +0.5144 [+0.4749, +0.5528] | +0.5089 [+0.4744, +0.5455] |
| pair=NEAR/USDT | +0.4873 [+0.4456, +0.5291] | +0.5091 [+0.4738, +0.5465] |
| pair=SOL/USDT | +0.4663 [+0.4242, +0.5088] | +0.4893 [+0.4556, +0.5247] |
| pair=XRP/USDT | +0.4822 [+0.4383, +0.5239] | +0.4968 [+0.4634, +0.5323] |
| pair=ZEC/USDT | +0.5053 [+0.4693, +0.5429] | +0.5084 [+0.4699, +0.5456] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4886 [+0.4510, +0.5258] | +0.5024 [+0.4730, +0.5326] |
| short_warmup=True | +0.4931 [+0.4422, +0.5419] | +0.5028 [+0.4605, +0.5423] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5155 [+0.4868, +0.5437] | +0.5105 [+0.4859, +0.5354] |
| volreg_on=True | +0.4737 [+0.4359, +0.5143] | +0.4894 [+0.4549, +0.5236] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2dxa/f02 | +0.098452 | False | -0.010605 | unavailable | unavailable |
| 057_mt2dxa/f03 | +0.122501 | False | -0.008729 | unavailable | unavailable |
| 057_mt2dxa/f04 | +0.118943 | False | -0.013753 | unavailable | unavailable |
| 057_mt2dxa/f05 | +0.106704 | False | -0.007153 | unavailable | unavailable |
| 057_mt2dxa/f06 | +0.099624 | False | -0.010942 | unavailable | unavailable |
| 057_mt2dxa/f07 | +0.108918 | False | -0.018970 | unavailable | unavailable |
| 057_mt2dxa/f08 | +0.101610 | False | -0.011828 | unavailable | unavailable |
| 057_mt2dxa/f09 | +0.113989 | False | +0.001098 | unavailable | unavailable |
| 057_mt2dxa/f10 | +0.116024 | False | +0.009763 | unavailable | unavailable |
| 057_mt2dxa/f11 | +0.114720 | False | -0.003354 | unavailable | unavailable |
| 057_mt2dxa/f12 | +0.113518 | False | -0.007802 | unavailable | unavailable |
| 057_mt2dxa/f13 | +0.111770 | False | +0.009717 | unavailable | unavailable |
| 057_mt2dxa/f14 | +0.143440 | False | -0.010158 | unavailable | unavailable |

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
- replay agreement: 057_mt2dxa/f02 pass (3465 bars, max diff +0.00000000), 057_mt2dxa/f03 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f04 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f05 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f06 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f07 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f08 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f09 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f10 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f11 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f12 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f13 pass (3850 bars, max diff +0.00000000), 057_mt2dxa/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['057_mt2dxa/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 057_mt2dxa/f02 0.314, 057_mt2dxa/f03 0.326, 057_mt2dxa/f04 0.326, 057_mt2dxa/f05 0.326, 057_mt2dxa/f06 0.326, 057_mt2dxa/f07 0.326, 057_mt2dxa/f08 0.326, 057_mt2dxa/f09 0.326, 057_mt2dxa/f10 0.326, 057_mt2dxa/f11 0.326, 057_mt2dxa/f12 0.326, 057_mt2dxa/f13 0.326, 057_mt2dxa/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4830 [+0.4483, +0.5159] | +0.4984 [+0.4725, +0.5252] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4826 [+0.4532, +0.5102] | +0.4913 [+0.4654, +0.5176] |
| tree | +0.4825 [+0.4501, +0.5131] | +0.4971 [+0.4727, +0.5218] |
| null | +0.4881 [+0.4573, +0.5179] | +0.4979 [+0.4724, +0.5229] |
| positive_control | +0.4999 [+0.4926, +0.5073] | +0.5005 [+0.4946, +0.5067] |
| model_minus_persistence | -0.0027 [-0.0437, +0.0373] | +0.0171 [-0.0188, +0.0529] |
| model_minus_linear | +0.0004 [-0.0132, +0.0137] | +0.0072 [-0.0028, +0.0171] |
| model_minus_tree | +0.0006 [-0.0069, +0.0083] | +0.0014 [-0.0048, +0.0079] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7624 [+0.7286, +0.7966] | +0.7916 [+0.7612, +0.8222] |
| persistence | +0.4778 [+0.4557, +0.5010] | +0.4998 [+0.4728, +0.5264] |
| linear | +0.7094 [+0.6828, +0.7361] | +0.7225 [+0.6935, +0.7515] |
| tree | +0.7602 [+0.7269, +0.7936] | +0.7807 [+0.7533, +0.8100] |
| null | +0.5502 [+0.5167, +0.5829] | +0.5916 [+0.5618, +0.6217] |
| positive_control | +0.6855 [+0.6786, +0.6927] | +0.6842 [+0.6780, +0.6914] |
| model_minus_persistence | +0.2846 [+0.2457, +0.3258] | +0.2918 [+0.2524, +0.3325] |
| model_minus_linear | +0.0530 [+0.0374, +0.0677] | +0.0691 [+0.0580, +0.0807] |
| model_minus_tree | +0.0022 [-0.0058, +0.0103] | +0.0108 [+0.0039, +0.0182] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.758; top-decile net -6.60 [-21.04, +8.30]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +58.60 | +48.60 |
| 2 | 51694 | +22.24 | +12.24 |
| 3 | 51694 | +7.58 | -2.42 |
| 4 | 51694 | +1.98 | -8.02 |
| 5 | 51694 | +4.52 | -5.48 |
| 6 | 51694 | +2.99 | -7.01 |
| 7 | 51694 | -0.82 | -10.82 |
| 8 | 51694 | -0.25 | -10.25 |
| 9 | 51694 | -1.89 | -11.89 |
| 10 | 51694 | +3.40 | -6.60 |

**late**: monotonicity -0.370; top-decile net -6.05 [-24.18, +11.15]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +14.80 | +4.80 |
| 2 | 60000 | +5.12 | -4.88 |
| 3 | 60000 | -5.01 | -15.01 |
| 4 | 60000 | -7.15 | -17.15 |
| 5 | 60000 | -12.01 | -22.01 |
| 6 | 60000 | -14.31 | -24.31 |
| 7 | 60000 | -11.22 | -21.22 |
| 8 | 60000 | -9.94 | -19.94 |
| 9 | 60000 | -6.17 | -16.17 |
| 10 | 60000 | +3.95 | -6.05 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4982 [+0.4670, +0.5268] | +0.5018 [+0.4787, +0.5259] |
| bbw_hi=True | +0.4795 [+0.4426, +0.5167] | +0.4926 [+0.4644, +0.5222] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4870 [+0.4546, +0.5166] | +0.5002 [+0.4759, +0.5249] |
| candidate=True | +0.4557 [+0.3828, +0.5310] | +0.4866 [+0.4351, +0.5370] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4826 [+0.4379, +0.5266] | +0.5037 [+0.4651, +0.5459] |
| pair=AVAX/USDT | +0.4654 [+0.4237, +0.5084] | +0.4987 [+0.4596, +0.5382] |
| pair=BCH/USDT | +0.4955 [+0.4520, +0.5351] | +0.5067 [+0.4719, +0.5423] |
| pair=DOT/USDT | +0.4810 [+0.4341, +0.5259] | +0.4988 [+0.4641, +0.5350] |
| pair=LINK/USDT | +0.4856 [+0.4434, +0.5296] | +0.4994 [+0.4620, +0.5397] |
| pair=LTC/USDT | +0.5020 [+0.4592, +0.5442] | +0.5084 [+0.4720, +0.5469] |
| pair=NEAR/USDT | +0.4763 [+0.4311, +0.5213] | +0.4993 [+0.4606, +0.5391] |
| pair=SOL/USDT | +0.4634 [+0.4202, +0.5102] | +0.4861 [+0.4488, +0.5251] |
| pair=XRP/USDT | +0.4840 [+0.4353, +0.5285] | +0.4913 [+0.4538, +0.5298] |
| pair=ZEC/USDT | +0.4932 [+0.4548, +0.5334] | +0.4994 [+0.4575, +0.5398] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4801 [+0.4374, +0.5218] | +0.4987 [+0.4658, +0.5310] |
| short_warmup=True | +0.4896 [+0.4395, +0.5382] | +0.4975 [+0.4523, +0.5411] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5071 [+0.4758, +0.5382] | +0.5055 [+0.4791, +0.5305] |
| volreg_on=True | +0.4696 [+0.4254, +0.5159] | +0.4851 [+0.4473, +0.5209] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 057_mt2dxa/f02 | +0.227720 | False | -0.003944 | unavailable | unavailable |
| 057_mt2dxa/f03 | +0.207183 | False | -0.005953 | unavailable | unavailable |
| 057_mt2dxa/f04 | +0.241891 | False | -0.006128 | unavailable | unavailable |
| 057_mt2dxa/f05 | +0.231414 | False | -0.002745 | unavailable | unavailable |
| 057_mt2dxa/f06 | +0.221817 | False | -0.004624 | unavailable | unavailable |
| 057_mt2dxa/f07 | +0.233056 | False | -0.011348 | unavailable | unavailable |
| 057_mt2dxa/f08 | +0.213696 | False | -0.003256 | unavailable | unavailable |
| 057_mt2dxa/f09 | +0.249904 | False | -0.000322 | unavailable | unavailable |
| 057_mt2dxa/f10 | +0.252262 | False | +0.002321 | unavailable | unavailable |
| 057_mt2dxa/f11 | +0.248583 | False | -0.003077 | unavailable | unavailable |
| 057_mt2dxa/f12 | +0.254149 | False | -0.004191 | unavailable | unavailable |
| 057_mt2dxa/f13 | +0.255229 | False | +0.002766 | unavailable | unavailable |
| 057_mt2dxa/f14 | +0.247219 | False | -0.006681 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnmt2@2
- plan sha 9fee5db73aceca73; commit 94efe321; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

