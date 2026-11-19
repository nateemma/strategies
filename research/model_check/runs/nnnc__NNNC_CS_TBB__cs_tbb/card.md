# Model card: nnnc / NNNC_CS_TBB / plan cs_tbb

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
- replay agreement: cs_tbb/f02 pass (3465 bars, max diff +0.00000000), cs_tbb/f03 pass (3850 bars, max diff +0.00000000), cs_tbb/f04 pass (3850 bars, max diff +0.00000000), cs_tbb/f05 pass (3850 bars, max diff +0.00000000), cs_tbb/f06 pass (3850 bars, max diff +0.00000000), cs_tbb/f07 pass (3850 bars, max diff +0.00000000), cs_tbb/f08 pass (3850 bars, max diff +0.00000000), cs_tbb/f09 pass (3850 bars, max diff +0.00000000), cs_tbb/f10 pass (3850 bars, max diff +0.00000000), cs_tbb/f11 pass (3850 bars, max diff +0.00000000), cs_tbb/f12 pass (3850 bars, max diff +0.00000000), cs_tbb/f13 pass (3850 bars, max diff +0.00000000), cs_tbb/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['cs_tbb/f02']
- warm-up parity (share of test bars with incomplete causal-input history): cs_tbb/f02 0.000, cs_tbb/f03 0.000, cs_tbb/f04 0.000, cs_tbb/f05 0.000, cs_tbb/f06 0.000, cs_tbb/f07 0.000, cs_tbb/f08 0.000, cs_tbb/f09 0.000, cs_tbb/f10 0.000, cs_tbb/f11 0.000, cs_tbb/f12 0.000, cs_tbb/f13 0.000, cs_tbb/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4879 [+0.4597, +0.5138] | +0.5049 [+0.4844, +0.5249] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5066 [+0.4931, +0.5202] | +0.5058 [+0.4928, +0.5186] |
| tree | +0.5047 [+0.4902, +0.5198] | +0.5151 [+0.5016, +0.5274] |
| null | +0.4966 [+0.4707, +0.5206] | +0.5001 [+0.4786, +0.5214] |
| positive_control | +0.5851 [+0.5789, +0.5917] | +0.5833 [+0.5779, +0.5887] |
| model_minus_persistence | +0.0021 [-0.0338, +0.0364] | +0.0235 [-0.0094, +0.0572] |
| model_minus_linear | -0.0187 [-0.0375, -0.0010] | -0.0009 [-0.0150, +0.0131] |
| model_minus_tree | -0.0168 [-0.0345, -0.0009] | -0.0102 [-0.0227, +0.0026] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5480 [+0.5273, +0.5680] | +0.5543 [+0.5374, +0.5702] |
| persistence | +0.4905 [+0.4718, +0.5104] | +0.4816 [+0.4596, +0.5021] |
| linear | +0.5377 [+0.5270, +0.5482] | +0.5399 [+0.5292, +0.5500] |
| tree | +0.5510 [+0.5396, +0.5634] | +0.5622 [+0.5502, +0.5734] |
| null | +0.5074 [+0.4870, +0.5267] | +0.5168 [+0.4998, +0.5333] |
| positive_control | +0.6897 [+0.6855, +0.6940] | +0.6886 [+0.6849, +0.6923] |
| model_minus_persistence | +0.0575 [+0.0282, +0.0849] | +0.0727 [+0.0444, +0.1012] |
| model_minus_linear | +0.0103 [-0.0040, +0.0242] | +0.0144 [+0.0033, +0.0261] |
| model_minus_tree | -0.0030 [-0.0167, +0.0095] | -0.0080 [-0.0179, +0.0024] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.697; top-decile net -3.19 [-20.27, +12.97]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +49.01 | +39.01 |
| 2 | 51694 | +20.60 | +10.60 |
| 3 | 51694 | +7.92 | -2.08 |
| 4 | 51694 | +5.59 | -4.41 |
| 5 | 51694 | +3.55 | -6.45 |
| 6 | 51694 | +3.09 | -6.91 |
| 7 | 51694 | -1.52 | -11.52 |
| 8 | 51694 | +1.63 | -8.37 |
| 9 | 51694 | +1.69 | -8.31 |
| 10 | 51694 | +6.81 | -3.19 |

**late**: monotonicity -0.200; top-decile net -9.74 [-29.08, +7.19]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +4.82 | -5.18 |
| 2 | 60000 | -1.44 | -11.44 |
| 3 | 60000 | +1.33 | -8.67 |
| 4 | 60000 | -9.55 | -19.55 |
| 5 | 60000 | -12.63 | -22.63 |
| 6 | 60000 | -10.74 | -20.74 |
| 7 | 60000 | -10.05 | -20.05 |
| 8 | 60000 | -3.80 | -13.80 |
| 9 | 60000 | -0.15 | -10.15 |
| 10 | 60000 | +0.26 | -9.74 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5049 [+0.4860, +0.5222] | +0.5058 [+0.4891, +0.5220] |
| bbw_hi=True | +0.4830 [+0.4510, +0.5162] | +0.5027 [+0.4799, +0.5266] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4895 [+0.4622, +0.5146] | +0.5054 [+0.4853, +0.5248] |
| candidate=True | +0.4411 [+0.2154, +0.6940] | +0.4927 [+0.3747, +0.6303] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4919 [+0.4559, +0.5286] | +0.5157 [+0.4837, +0.5476] |
| pair=AVAX/USDT | +0.4743 [+0.4398, +0.5098] | +0.4960 [+0.4664, +0.5253] |
| pair=BCH/USDT | +0.4988 [+0.4657, +0.5308] | +0.5189 [+0.4920, +0.5453] |
| pair=DOT/USDT | +0.4852 [+0.4490, +0.5200] | +0.5116 [+0.4839, +0.5391] |
| pair=LINK/USDT | +0.4861 [+0.4492, +0.5216] | +0.4970 [+0.4655, +0.5281] |
| pair=LTC/USDT | +0.4980 [+0.4623, +0.5333] | +0.5098 [+0.4781, +0.5418] |
| pair=NEAR/USDT | +0.4841 [+0.4491, +0.5192] | +0.5153 [+0.4832, +0.5474] |
| pair=SOL/USDT | +0.4631 [+0.4252, +0.5016] | +0.4886 [+0.4580, +0.5206] |
| pair=XRP/USDT | +0.4923 [+0.4520, +0.5305] | +0.4998 [+0.4693, +0.5304] |
| pair=ZEC/USDT | +0.5075 [+0.4733, +0.5431] | +0.5083 [+0.4743, +0.5417] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4879 [+0.4597, +0.5138] | +0.5049 [+0.4844, +0.5249] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5127 [+0.4906, +0.5349] | +0.5119 [+0.4918, +0.5302] |
| volreg_on=True | +0.4727 [+0.4354, +0.5115] | +0.4944 [+0.4638, +0.5250] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| cs_tbb/f02 | +0.036730 | False | -0.027411 | unavailable | unavailable |
| cs_tbb/f03 | +0.042710 | False | -0.008947 | unavailable | unavailable |
| cs_tbb/f04 | +0.048586 | False | -0.052541 | unavailable | unavailable |
| cs_tbb/f05 | +0.044122 | False | -0.018583 | unavailable | unavailable |
| cs_tbb/f06 | +0.044190 | False | -0.032110 | unavailable | unavailable |
| cs_tbb/f07 | +0.054516 | False | -0.033180 | unavailable | unavailable |
| cs_tbb/f08 | +0.049223 | False | -0.041472 | unavailable | unavailable |
| cs_tbb/f09 | +0.044344 | False | -0.003765 | unavailable | unavailable |
| cs_tbb/f10 | +0.045735 | False | +0.015803 | unavailable | unavailable |
| cs_tbb/f11 | +0.048881 | False | -0.005417 | unavailable | unavailable |
| cs_tbb/f12 | +0.044076 | False | -0.019310 | unavailable | unavailable |
| cs_tbb/f13 | +0.041337 | False | +0.037390 | unavailable | unavailable |
| cs_tbb/f14 | +0.042223 | False | -0.026861 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha fd71bf2ee7f1033f; commit 12a1e716; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

