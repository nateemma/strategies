# Model card: nnmt / NNMT_LR_RI_PreG24 / plan 040_mt_lr_ri

## Verdict (flow): **MODEL_FAIL**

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
- replay agreement: 040_mt_lr_ri/f02 pass (12105 bars, max diff +0.00000000), 040_mt_lr_ri/f03 pass (86400 bars, max diff +0.00000000), 040_mt_lr_ri/f04 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f05 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f06 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f07 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f08 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f09 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f10 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f11 pass (86400 bars, max diff +0.00000000), 040_mt_lr_ri/f12 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f13 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f14 pass (13450 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['040_mt_lr_ri/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 040_mt_lr_ri/f02 0.314, 040_mt_lr_ri/f03 0.326, 040_mt_lr_ri/f04 0.326, 040_mt_lr_ri/f05 0.326, 040_mt_lr_ri/f06 0.326, 040_mt_lr_ri/f07 0.326, 040_mt_lr_ri/f08 0.326, 040_mt_lr_ri/f09 0.326, 040_mt_lr_ri/f10 0.326, 040_mt_lr_ri/f11 0.326, 040_mt_lr_ri/f12 0.326, 040_mt_lr_ri/f13 0.326, 040_mt_lr_ri/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4894 [+0.4737, +0.5044] | +0.4976 [+0.4807, +0.5149] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4891 [+0.4733, +0.5041] | +0.4980 [+0.4817, +0.5154] |
| tree | +0.4874 [+0.4718, +0.5024] | +0.4978 [+0.4814, +0.5152] |
| null | +0.4891 [+0.4729, +0.5037] | +0.5073 [+0.4919, +0.5236] |
| positive_control | +0.5223 [+0.5172, +0.5272] | +0.5244 [+0.5194, +0.5295] |
| model_minus_persistence | +0.0037 [-0.0306, +0.0363] | +0.0163 [-0.0205, +0.0541] |
| model_minus_linear | +0.0003 [-0.0035, +0.0042] | -0.0004 [-0.0039, +0.0029] |
| model_minus_tree | +0.0020 [-0.0010, +0.0050] | -0.0002 [-0.0032, +0.0026] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9009 [+0.8891, +0.9124] | +0.9021 [+0.8907, +0.9136] |
| persistence | +0.4882 [+0.4682, +0.5091] | +0.5064 [+0.4860, +0.5254] |
| linear | +0.8897 [+0.8784, +0.9010] | +0.8906 [+0.8795, +0.9017] |
| tree | +0.8905 [+0.8791, +0.9016] | +0.8933 [+0.8820, +0.9045] |
| null | +0.4998 [+0.4855, +0.5141] | +0.5062 [+0.4925, +0.5203] |
| positive_control | +0.6862 [+0.6826, +0.6898] | +0.6853 [+0.6818, +0.6888] |
| model_minus_persistence | +0.4126 [+0.3845, +0.4396] | +0.3957 [+0.3694, +0.4225] |
| model_minus_linear | +0.0111 [+0.0079, +0.0143] | +0.0115 [+0.0087, +0.0144] |
| model_minus_tree | +0.0104 [+0.0075, +0.0133] | +0.0088 [+0.0063, +0.0113] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.976; top-decile net -20.74 [-48.03, +6.20]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +25.45 | +15.45 |
| 2 | 51694 | +18.49 | +8.49 |
| 3 | 51694 | +13.82 | +3.83 |
| 4 | 51694 | +11.21 | +1.21 |
| 5 | 51694 | +11.66 | +1.66 |
| 6 | 51694 | +9.87 | -0.14 |
| 7 | 51694 | +7.82 | -2.18 |
| 8 | 51694 | +9.52 | -0.48 |
| 9 | 51694 | +1.27 | -8.73 |
| 10 | 51694 | -10.74 | -20.74 |

**late**: monotonicity -0.612; top-decile net -11.82 [-36.99, +13.03]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -2.29 | -12.29 |
| 2 | 60000 | +0.12 | -9.88 |
| 3 | 60000 | +6.70 | -3.30 |
| 4 | 60000 | -1.32 | -11.32 |
| 5 | 60000 | -5.79 | -15.79 |
| 6 | 60000 | -5.86 | -15.86 |
| 7 | 60000 | -6.79 | -16.79 |
| 8 | 60000 | -14.22 | -24.22 |
| 9 | 60000 | -10.68 | -20.68 |
| 10 | 60000 | -1.82 | -11.82 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4884 [+0.4687, +0.5067] | +0.4991 [+0.4791, +0.5191] |
| bbw_hi=True | +0.4906 [+0.4699, +0.5108] | +0.4969 [+0.4753, +0.5201] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4928 [+0.4768, +0.5091] | +0.4957 [+0.4787, +0.5132] |
| candidate=True | +0.5033 [+0.4640, +0.5448] | +0.5250 [+0.4833, +0.5682] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4815 [+0.4554, +0.5085] | +0.4910 [+0.4682, +0.5152] |
| pair=AVAX/USDT | +0.4828 [+0.4568, +0.5071] | +0.5145 [+0.4903, +0.5396] |
| pair=BCH/USDT | +0.4920 [+0.4687, +0.5163] | +0.4946 [+0.4724, +0.5168] |
| pair=DOT/USDT | +0.4950 [+0.4711, +0.5175] | +0.5074 [+0.4842, +0.5320] |
| pair=LINK/USDT | +0.5117 [+0.4883, +0.5342] | +0.5112 [+0.4883, +0.5359] |
| pair=LTC/USDT | +0.4903 [+0.4660, +0.5131] | +0.4946 [+0.4722, +0.5167] |
| pair=NEAR/USDT | +0.4914 [+0.4689, +0.5133] | +0.4716 [+0.4492, +0.4950] |
| pair=SOL/USDT | +0.4923 [+0.4684, +0.5152] | +0.5152 [+0.4904, +0.5408] |
| pair=XRP/USDT | +0.4831 [+0.4546, +0.5094] | +0.5131 [+0.4903, +0.5372] |
| pair=ZEC/USDT | +0.4737 [+0.4504, +0.4975] | +0.4669 [+0.4435, +0.4901] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4891 [+0.4693, +0.5087] | +0.4954 [+0.4752, +0.5163] |
| short_warmup=True | +0.4900 [+0.4635, +0.5160] | +0.5023 [+0.4738, +0.5316] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4904 [+0.4711, +0.5100] | +0.4912 [+0.4736, +0.5098] |
| volreg_on=True | +0.4865 [+0.4594, +0.5134] | +0.5070 [+0.4764, +0.5379] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 040_mt_lr_ri/f02 | +0.249000 | False | -0.002044 | unavailable | unavailable |
| 040_mt_lr_ri/f03 | +0.249067 | False | -0.002929 | unavailable | unavailable |
| 040_mt_lr_ri/f04 | +0.259715 | False | -0.000109 | unavailable | unavailable |
| 040_mt_lr_ri/f05 | +0.260706 | False | -0.000812 | unavailable | unavailable |
| 040_mt_lr_ri/f06 | +0.261649 | False | -0.005302 | unavailable | unavailable |
| 040_mt_lr_ri/f07 | +0.261787 | False | -0.007784 | unavailable | unavailable |
| 040_mt_lr_ri/f08 | +0.265537 | False | +0.003363 | unavailable | unavailable |
| 040_mt_lr_ri/f09 | +0.266508 | False | +0.000776 | unavailable | unavailable |
| 040_mt_lr_ri/f10 | +0.260103 | False | -0.005183 | unavailable | unavailable |
| 040_mt_lr_ri/f11 | +0.265198 | False | +0.000322 | unavailable | unavailable |
| 040_mt_lr_ri/f12 | +0.259186 | False | -0.001673 | unavailable | unavailable |
| 040_mt_lr_ri/f13 | +0.256075 | False | -0.003085 | unavailable | unavailable |
| 040_mt_lr_ri/f14 | +0.256576 | False | -0.003365 | unavailable | unavailable |

## Verdict (momentum): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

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
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 040_mt_lr_ri/f02 pass (12105 bars, max diff +0.00000000), 040_mt_lr_ri/f03 pass (86400 bars, max diff +0.00000000), 040_mt_lr_ri/f04 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f05 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f06 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f07 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f08 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f09 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f10 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f11 pass (86400 bars, max diff +0.00000000), 040_mt_lr_ri/f12 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f13 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f14 pass (13450 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['040_mt_lr_ri/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 040_mt_lr_ri/f02 0.314, 040_mt_lr_ri/f03 0.326, 040_mt_lr_ri/f04 0.326, 040_mt_lr_ri/f05 0.326, 040_mt_lr_ri/f06 0.326, 040_mt_lr_ri/f07 0.326, 040_mt_lr_ri/f08 0.326, 040_mt_lr_ri/f09 0.326, 040_mt_lr_ri/f10 0.326, 040_mt_lr_ri/f11 0.326, 040_mt_lr_ri/f12 0.326, 040_mt_lr_ri/f13 0.326, 040_mt_lr_ri/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4850 [+0.4644, +0.5068] | +0.4931 [+0.4704, +0.5141] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4814 [+0.4611, +0.5022] | +0.4866 [+0.4642, +0.5080] |
| tree | +0.4819 [+0.4608, +0.5040] | +0.4868 [+0.4636, +0.5088] |
| null | +0.4920 [+0.4702, +0.5125] | +0.4902 [+0.4681, +0.5120] |
| positive_control | +0.5120 [+0.5059, +0.5184] | +0.5113 [+0.5056, +0.5174] |
| model_minus_persistence | -0.0007 [-0.0131, +0.0109] | +0.0118 [-0.0004, +0.0239] |
| model_minus_linear | +0.0036 [-0.0022, +0.0095] | +0.0065 [+0.0029, +0.0101] |
| model_minus_tree | +0.0031 [-0.0036, +0.0099] | +0.0063 [+0.0007, +0.0123] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9601 [+0.9549, +0.9657] | +0.9624 [+0.9572, +0.9678] |
| persistence | +0.8026 [+0.7910, +0.8150] | +0.8146 [+0.8026, +0.8261] |
| linear | +0.9451 [+0.9397, +0.9509] | +0.9470 [+0.9419, +0.9524] |
| tree | +0.9490 [+0.9435, +0.9548] | +0.9516 [+0.9463, +0.9571] |
| null | +0.5052 [+0.4874, +0.5243] | +0.4960 [+0.4779, +0.5135] |
| positive_control | +0.7703 [+0.7672, +0.7734] | +0.7704 [+0.7672, +0.7736] |
| model_minus_persistence | +0.1575 [+0.1477, +0.1666] | +0.1478 [+0.1384, +0.1572] |
| model_minus_linear | +0.0150 [+0.0135, +0.0166] | +0.0154 [+0.0138, +0.0169] |
| model_minus_tree | +0.0111 [+0.0096, +0.0127] | +0.0108 [+0.0093, +0.0123] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.721; top-decile net -1.23 [-22.69, +20.43]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +19.93 | +9.93 |
| 2 | 51694 | +27.81 | +17.81 |
| 3 | 51694 | +15.66 | +5.66 |
| 4 | 51694 | +7.21 | -2.79 |
| 5 | 51694 | +6.75 | -3.25 |
| 6 | 51694 | +4.25 | -5.75 |
| 7 | 51694 | +5.27 | -4.73 |
| 8 | 51694 | +4.01 | -5.99 |
| 9 | 51694 | -1.29 | -11.29 |
| 10 | 51694 | +8.77 | -1.23 |

**late**: monotonicity +0.382; top-decile net -14.06 [-36.43, +7.54]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -12.78 | -22.78 |
| 2 | 60000 | -12.56 | -22.56 |
| 3 | 60000 | -8.04 | -18.04 |
| 4 | 60000 | +0.97 | -9.03 |
| 5 | 60000 | +3.15 | -6.85 |
| 6 | 60000 | -2.70 | -12.70 |
| 7 | 60000 | -2.06 | -12.06 |
| 8 | 60000 | -0.26 | -10.26 |
| 9 | 60000 | -3.60 | -13.60 |
| 10 | 60000 | -4.06 | -14.06 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4933 [+0.4724, +0.5131] | +0.4974 [+0.4766, +0.5197] |
| bbw_hi=True | +0.4805 [+0.4546, +0.5084] | +0.4893 [+0.4622, +0.5164] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4901 [+0.4695, +0.5105] | +0.4930 [+0.4706, +0.5138] |
| candidate=True | +0.4880 [+0.4522, +0.5268] | +0.5077 [+0.4766, +0.5397] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4840 [+0.4518, +0.5186] | +0.4870 [+0.4579, +0.5155] |
| pair=AVAX/USDT | +0.4975 [+0.4689, +0.5281] | +0.4994 [+0.4706, +0.5283] |
| pair=BCH/USDT | +0.4694 [+0.4400, +0.4985] | +0.4863 [+0.4583, +0.5144] |
| pair=DOT/USDT | +0.4879 [+0.4586, +0.5181] | +0.4983 [+0.4681, +0.5261] |
| pair=LINK/USDT | +0.5022 [+0.4697, +0.5371] | +0.5037 [+0.4736, +0.5338] |
| pair=LTC/USDT | +0.4771 [+0.4457, +0.5074] | +0.4839 [+0.4549, +0.5121] |
| pair=NEAR/USDT | +0.4836 [+0.4507, +0.5151] | +0.4779 [+0.4473, +0.5078] |
| pair=SOL/USDT | +0.4928 [+0.4605, +0.5249] | +0.5063 [+0.4766, +0.5363] |
| pair=XRP/USDT | +0.4767 [+0.4472, +0.5057] | +0.4985 [+0.4689, +0.5273] |
| pair=ZEC/USDT | +0.4715 [+0.4411, +0.5007] | +0.4875 [+0.4568, +0.5181] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4829 [+0.4579, +0.5081] | +0.4958 [+0.4683, +0.5227] |
| short_warmup=True | +0.4894 [+0.4521, +0.5256] | +0.4873 [+0.4493, +0.5270] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4879 [+0.4618, +0.5131] | +0.4895 [+0.4637, +0.5162] |
| volreg_on=True | +0.4812 [+0.4498, +0.5151] | +0.4980 [+0.4633, +0.5309] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 040_mt_lr_ri/f02 | +0.264449 | False | -0.000111 | unavailable | unavailable |
| 040_mt_lr_ri/f03 | +0.296227 | False | -0.000576 | unavailable | unavailable |
| 040_mt_lr_ri/f04 | +0.292130 | False | -0.000033 | unavailable | unavailable |
| 040_mt_lr_ri/f05 | +0.277568 | False | -0.007397 | unavailable | unavailable |
| 040_mt_lr_ri/f06 | +0.291986 | False | -0.002697 | unavailable | unavailable |
| 040_mt_lr_ri/f07 | +0.301740 | False | +0.002249 | unavailable | unavailable |
| 040_mt_lr_ri/f08 | +0.293843 | False | +0.001253 | unavailable | unavailable |
| 040_mt_lr_ri/f09 | +0.295345 | False | +0.001005 | unavailable | unavailable |
| 040_mt_lr_ri/f10 | +0.292856 | False | -0.002284 | unavailable | unavailable |
| 040_mt_lr_ri/f11 | +0.294029 | False | -0.001101 | unavailable | unavailable |
| 040_mt_lr_ri/f12 | +0.274145 | False | +0.002953 | unavailable | unavailable |
| 040_mt_lr_ri/f13 | +0.276004 | False | -0.000700 | unavailable | unavailable |
| 040_mt_lr_ri/f14 | +0.283331 | False | +0.000999 | unavailable | unavailable |

## Verdict (risk): **REFUSED_INSTRUMENT**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

Failed instrument checks: positive_control_above_chance[early], positive_control_above_chance[late]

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
- positive control above chance: {'early': False, 'late': False}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: 040_mt_lr_ri/f02 pass (12105 bars, max diff +0.00000000), 040_mt_lr_ri/f03 pass (86400 bars, max diff +0.00000000), 040_mt_lr_ri/f04 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f05 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f06 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f07 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f08 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f09 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f10 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f11 pass (86400 bars, max diff +0.00000000), 040_mt_lr_ri/f12 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f13 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f14 pass (13450 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['040_mt_lr_ri/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 040_mt_lr_ri/f02 0.314, 040_mt_lr_ri/f03 0.326, 040_mt_lr_ri/f04 0.326, 040_mt_lr_ri/f05 0.326, 040_mt_lr_ri/f06 0.326, 040_mt_lr_ri/f07 0.326, 040_mt_lr_ri/f08 0.326, 040_mt_lr_ri/f09 0.326, 040_mt_lr_ri/f10 0.326, 040_mt_lr_ri/f11 0.326, 040_mt_lr_ri/f12 0.326, 040_mt_lr_ri/f13 0.326, 040_mt_lr_ri/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5090 [+0.4852, +0.5334] | +0.5037 [+0.4830, +0.5252] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5113 [+0.4905, +0.5325] | +0.5027 [+0.4839, +0.5220] |
| tree | +0.5100 [+0.4886, +0.5316] | +0.5036 [+0.4850, +0.5228] |
| null | +0.5100 [+0.4881, +0.5334] | +0.4967 [+0.4757, +0.5183] |
| positive_control | +0.5028 [+0.4964, +0.5095] | +0.5008 [+0.4950, +0.5066] |
| model_minus_persistence | +0.0232 [-0.0159, +0.0602] | +0.0224 [-0.0120, +0.0585] |
| model_minus_linear | -0.0023 [-0.0111, +0.0058] | +0.0010 [-0.0045, +0.0066] |
| model_minus_tree | -0.0010 [-0.0078, +0.0052] | +0.0001 [-0.0044, +0.0049] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9385 [+0.9296, +0.9476] | +0.9332 [+0.9255, +0.9412] |
| persistence | +0.5324 [+0.5014, +0.5630] | +0.5009 [+0.4709, +0.5314] |
| linear | +0.9099 [+0.9012, +0.9187] | +0.9032 [+0.8958, +0.9111] |
| tree | +0.9141 [+0.9056, +0.9228] | +0.9098 [+0.9022, +0.9176] |
| null | +0.5276 [+0.5080, +0.5473] | +0.5585 [+0.5391, +0.5772] |
| positive_control | +0.7190 [+0.7150, +0.7230] | +0.7220 [+0.7185, +0.7258] |
| model_minus_persistence | +0.4061 [+0.3746, +0.4394] | +0.4322 [+0.4008, +0.4641] |
| model_minus_linear | +0.0287 [+0.0257, +0.0317] | +0.0300 [+0.0275, +0.0324] |
| model_minus_tree | +0.0245 [+0.0221, +0.0270] | +0.0233 [+0.0211, +0.0255] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.976; top-decile net +22.11 [-5.41, +48.07]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +0.71 | -9.29 |
| 2 | 51694 | +1.05 | -8.95 |
| 3 | 51694 | +0.89 | -9.11 |
| 4 | 51694 | +7.72 | -2.28 |
| 5 | 51694 | +7.43 | -2.57 |
| 6 | 51694 | +8.71 | -1.29 |
| 7 | 51694 | +9.53 | -0.47 |
| 8 | 51694 | +13.64 | +3.64 |
| 9 | 51694 | +16.59 | +6.59 |
| 10 | 51694 | +32.11 | +22.11 |

**late**: monotonicity -0.261; top-decile net -11.26 [-38.01, +13.66]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +0.32 | -9.68 |
| 2 | 60000 | +3.65 | -6.36 |
| 3 | 60000 | -3.17 | -13.17 |
| 4 | 60000 | -6.78 | -16.78 |
| 5 | 60000 | -8.61 | -18.61 |
| 6 | 60000 | -12.10 | -22.10 |
| 7 | 60000 | -7.67 | -17.67 |
| 8 | 60000 | -2.80 | -12.80 |
| 9 | 60000 | -3.52 | -13.52 |
| 10 | 60000 | -1.26 | -11.26 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5000 [+0.4737, +0.5254] | +0.5009 [+0.4773, +0.5260] |
| bbw_hi=True | +0.5074 [+0.4762, +0.5378] | +0.5058 [+0.4793, +0.5318] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5044 [+0.4802, +0.5285] | +0.5033 [+0.4829, +0.5250] |
| candidate=True | +0.5102 [+0.4605, +0.5614] | +0.4949 [+0.4520, +0.5357] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5237 [+0.4905, +0.5560] | +0.4941 [+0.4645, +0.5244] |
| pair=AVAX/USDT | +0.5023 [+0.4682, +0.5352] | +0.5062 [+0.4788, +0.5355] |
| pair=BCH/USDT | +0.5182 [+0.4866, +0.5496] | +0.4864 [+0.4572, +0.5147] |
| pair=DOT/USDT | +0.5132 [+0.4779, +0.5483] | +0.5143 [+0.4866, +0.5433] |
| pair=LINK/USDT | +0.5105 [+0.4775, +0.5454] | +0.5152 [+0.4846, +0.5480] |
| pair=LTC/USDT | +0.4909 [+0.4581, +0.5251] | +0.5037 [+0.4745, +0.5334] |
| pair=NEAR/USDT | +0.5061 [+0.4740, +0.5371] | +0.4987 [+0.4682, +0.5298] |
| pair=SOL/USDT | +0.5205 [+0.4831, +0.5590] | +0.5173 [+0.4864, +0.5489] |
| pair=XRP/USDT | +0.5128 [+0.4753, +0.5503] | +0.5068 [+0.4751, +0.5385] |
| pair=ZEC/USDT | +0.4902 [+0.4571, +0.5203] | +0.4900 [+0.4589, +0.5200] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5015 [+0.4737, +0.5321] | +0.5073 [+0.4813, +0.5347] |
| short_warmup=True | +0.5245 [+0.4808, +0.5661] | +0.4960 [+0.4601, +0.5344] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4948 [+0.4674, +0.5216] | +0.4965 [+0.4719, +0.5208] |
| volreg_on=True | +0.5259 [+0.4883, +0.5650] | +0.5130 [+0.4784, +0.5475] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 040_mt_lr_ri/f02 | +0.285361 | False | +0.004733 | unavailable | unavailable |
| 040_mt_lr_ri/f03 | +0.291500 | False | +0.000033 | unavailable | unavailable |
| 040_mt_lr_ri/f04 | +0.299030 | False | +0.006347 | unavailable | unavailable |
| 040_mt_lr_ri/f05 | +0.291571 | False | +0.002141 | unavailable | unavailable |
| 040_mt_lr_ri/f06 | +0.299095 | False | +0.001247 | unavailable | unavailable |
| 040_mt_lr_ri/f07 | +0.295911 | False | +0.003095 | unavailable | unavailable |
| 040_mt_lr_ri/f08 | +0.298504 | False | +0.001236 | unavailable | unavailable |
| 040_mt_lr_ri/f09 | +0.291314 | False | -0.000563 | unavailable | unavailable |
| 040_mt_lr_ri/f10 | +0.290926 | False | -0.000623 | unavailable | unavailable |
| 040_mt_lr_ri/f11 | +0.293866 | False | -0.003724 | unavailable | unavailable |
| 040_mt_lr_ri/f12 | +0.284257 | False | +0.003991 | unavailable | unavailable |
| 040_mt_lr_ri/f13 | +0.284825 | False | -0.002199 | unavailable | unavailable |
| 040_mt_lr_ri/f14 | +0.290736 | False | +0.002520 | unavailable | unavailable |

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
- replay agreement: 040_mt_lr_ri/f02 pass (12105 bars, max diff +0.00000000), 040_mt_lr_ri/f03 pass (86400 bars, max diff +0.00000000), 040_mt_lr_ri/f04 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f05 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f06 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f07 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f08 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f09 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f10 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f11 pass (86400 bars, max diff +0.00000000), 040_mt_lr_ri/f12 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f13 pass (13450 bars, max diff +0.00000000), 040_mt_lr_ri/f14 pass (13450 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['040_mt_lr_ri/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 040_mt_lr_ri/f02 0.314, 040_mt_lr_ri/f03 0.326, 040_mt_lr_ri/f04 0.326, 040_mt_lr_ri/f05 0.326, 040_mt_lr_ri/f06 0.326, 040_mt_lr_ri/f07 0.326, 040_mt_lr_ri/f08 0.326, 040_mt_lr_ri/f09 0.326, 040_mt_lr_ri/f10 0.326, 040_mt_lr_ri/f11 0.326, 040_mt_lr_ri/f12 0.326, 040_mt_lr_ri/f13 0.326, 040_mt_lr_ri/f14 0.345

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5167 [+0.4883, +0.5470] | +0.5039 [+0.4795, +0.5275] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5273 [+0.5080, +0.5476] | +0.5163 [+0.4957, +0.5352] |
| tree | +0.5238 [+0.4990, +0.5494] | +0.5100 [+0.4817, +0.5370] |
| null | +0.4988 [+0.4704, +0.5293] | +0.5011 [+0.4777, +0.5244] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0309 [-0.0140, +0.0727] | +0.0225 [-0.0193, +0.0651] |
| model_minus_linear | -0.0107 [-0.0324, +0.0126] | -0.0124 [-0.0281, +0.0038] |
| model_minus_tree | -0.0071 [-0.0247, +0.0121] | -0.0061 [-0.0230, +0.0113] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9660 [+0.9595, +0.9726] | +0.9603 [+0.9553, +0.9653] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9257 [+0.9192, +0.9323] | +0.9256 [+0.9200, +0.9318] |
| tree | +0.9668 [+0.9616, +0.9721] | +0.9604 [+0.9562, +0.9646] |
| null | +0.5396 [+0.5175, +0.5633] | +0.5749 [+0.5576, +0.5910] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6436 [+0.6178, +0.6686] | +0.6761 [+0.6542, +0.6974] |
| model_minus_linear | +0.0403 [+0.0353, +0.0455] | +0.0347 [+0.0307, +0.0386] |
| model_minus_tree | -0.0008 [-0.0038, +0.0021] | -0.0001 [-0.0017, +0.0017] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.952; top-decile net +55.26 [+24.75, +84.85]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 34414 | -9.43 | -19.43 |
| 2 | 76462 | -0.25 | -10.25 |
| 3 | 44206 | -2.71 | -12.71 |
| 4 | 51694 | -0.30 | -10.30 |
| 5 | 51694 | +1.55 | -8.45 |
| 6 | 51694 | +5.08 | -4.92 |
| 7 | 51694 | +11.16 | +1.16 |
| 8 | 51694 | +8.51 | -1.49 |
| 9 | 51694 | +16.09 | +6.09 |
| 10 | 51694 | +65.26 | +55.26 |

**late**: monotonicity -0.054; top-decile net +20.94 [-12.32, +53.55]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 16124 | +1.38 | -8.62 |
| 2 | 111346 | -12.85 | -22.85 |
| 3 | 64415 | +2.19 | -7.81 |
| 4 | 51840 | -3.80 | -13.80 |
| 5 | 56275 | -6.46 | -16.46 |
| 6 | 60000 | -13.82 | -23.82 |
| 7 | 60000 | -8.93 | -18.93 |
| 8 | 60000 | -8.27 | -18.27 |
| 9 | 60000 | -11.39 | -21.39 |
| 10 | 60000 | +30.94 | +20.94 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4976 [+0.4551, +0.5422] | +0.5047 [+0.4852, +0.5231] |
| bbw_hi=True | +0.5216 [+0.4913, +0.5512] | +0.5120 [+0.4840, +0.5381] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5060 [+0.4776, +0.5354] | +0.5001 [+0.4794, +0.5202] |
| candidate=True | +0.5195 [+0.4619, +0.5769] | +0.5217 [+0.4822, +0.5621] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5224 [+0.4867, +0.5595] | +0.5049 [+0.4733, +0.5358] |
| pair=AVAX/USDT | +0.5203 [+0.4822, +0.5597] | +0.4999 [+0.4655, +0.5312] |
| pair=BCH/USDT | +0.5133 [+0.4766, +0.5500] | +0.5103 [+0.4783, +0.5409] |
| pair=DOT/USDT | +0.5165 [+0.4764, +0.5579] | +0.4989 [+0.4675, +0.5315] |
| pair=LINK/USDT | +0.5106 [+0.4707, +0.5527] | +0.4902 [+0.4553, +0.5219] |
| pair=LTC/USDT | +0.4970 [+0.4524, +0.5410] | +0.5047 [+0.4697, +0.5400] |
| pair=NEAR/USDT | +0.5302 [+0.4955, +0.5662] | +0.5053 [+0.4714, +0.5362] |
| pair=SOL/USDT | +0.5292 [+0.4870, +0.5711] | +0.5034 [+0.4707, +0.5332] |
| pair=XRP/USDT | +0.5141 [+0.4699, +0.5623] | +0.5040 [+0.4707, +0.5367] |
| pair=ZEC/USDT | +0.5338 [+0.5026, +0.5662] | +0.5230 [+0.4904, +0.5578] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5227 [+0.4875, +0.5588] | +0.5065 [+0.4753, +0.5355] |
| short_warmup=True | +0.5039 [+0.4508, +0.5572] | +0.4990 [+0.4601, +0.5413] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4970 [+0.4640, +0.5317] | +0.4995 [+0.4757, +0.5229] |
| volreg_on=True | +0.5305 [+0.4931, +0.5687] | +0.5152 [+0.4798, +0.5492] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 040_mt_lr_ri/f02 | +0.231728 | False | +0.005225 | unavailable | unavailable |
| 040_mt_lr_ri/f03 | +0.302185 | False | +0.004594 | unavailable | unavailable |
| 040_mt_lr_ri/f04 | +0.349209 | False | +0.005458 | unavailable | unavailable |
| 040_mt_lr_ri/f05 | +0.319830 | False | +0.005453 | unavailable | unavailable |
| 040_mt_lr_ri/f06 | +0.332299 | False | +0.005773 | unavailable | unavailable |
| 040_mt_lr_ri/f07 | +0.378532 | False | +0.005919 | unavailable | unavailable |
| 040_mt_lr_ri/f08 | +0.396650 | False | +0.000911 | unavailable | unavailable |
| 040_mt_lr_ri/f09 | +0.328882 | False | +0.003592 | unavailable | unavailable |
| 040_mt_lr_ri/f10 | +0.310459 | False | +0.000887 | unavailable | unavailable |
| 040_mt_lr_ri/f11 | +0.371515 | False | +0.003455 | unavailable | unavailable |
| 040_mt_lr_ri/f12 | +0.350447 | False | +0.003740 | unavailable | unavailable |
| 040_mt_lr_ri/f13 | +0.301743 | False | -0.001221 | unavailable | unavailable |
| 040_mt_lr_ri/f14 | +0.259441 | False | +0.004206 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnmt@1
- plan sha 6eb3506f54f75a07; commit b5a8c55b; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

