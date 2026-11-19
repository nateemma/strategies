# Model card: nnnc / NNNC_LB_RAF / plan lb_raf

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
- replay agreement: lb_raf/f02 pass (3465 bars, max diff +0.00000000), lb_raf/f03 pass (3850 bars, max diff +0.00000000), lb_raf/f04 pass (3850 bars, max diff +0.00000000), lb_raf/f05 pass (3850 bars, max diff +0.00000000), lb_raf/f06 pass (3850 bars, max diff +0.00000000), lb_raf/f07 pass (3850 bars, max diff +0.00000000), lb_raf/f08 pass (3850 bars, max diff +0.00000000), lb_raf/f09 pass (3850 bars, max diff +0.00000000), lb_raf/f10 pass (3850 bars, max diff +0.00000000), lb_raf/f11 pass (3850 bars, max diff +0.00000000), lb_raf/f12 pass (3850 bars, max diff +0.00000000), lb_raf/f13 pass (3850 bars, max diff +0.00000000), lb_raf/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['lb_raf/f02']
- warm-up parity (share of test bars with incomplete causal-input history): lb_raf/f02 0.000, lb_raf/f03 0.000, lb_raf/f04 0.000, lb_raf/f05 0.000, lb_raf/f06 0.000, lb_raf/f07 0.000, lb_raf/f08 0.000, lb_raf/f09 0.000, lb_raf/f10 0.000, lb_raf/f11 0.000, lb_raf/f12 0.000, lb_raf/f13 0.000, lb_raf/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4993 [+0.4692, +0.5272] | +0.5023 [+0.4760, +0.5305] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5072 [+0.4908, +0.5249] | +0.4951 [+0.4756, +0.5140] |
| tree | +0.5146 [+0.5048, +0.5253] | +0.5041 [+0.4906, +0.5176] |
| null | +0.5063 [+0.4799, +0.5334] | +0.4977 [+0.4698, +0.5242] |
| positive_control | +0.5098 [+0.5066, +0.5128] | +0.5095 [+0.5068, +0.5123] |
| model_minus_persistence | +0.0135 [-0.0253, +0.0500] | +0.0210 [-0.0153, +0.0595] |
| model_minus_linear | -0.0079 [-0.0336, +0.0165] | +0.0072 [-0.0160, +0.0322] |
| model_minus_tree | -0.0154 [-0.0472, +0.0145] | -0.0019 [-0.0299, +0.0287] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5005 [+0.4718, +0.5293] | +0.4974 [+0.4709, +0.5229] |
| persistence | +0.4775 [+0.4478, +0.5076] | +0.5097 [+0.4784, +0.5409] |
| linear | +0.5070 [+0.4856, +0.5305] | +0.5130 [+0.4906, +0.5340] |
| tree | +0.5041 [+0.4867, +0.5230] | +0.4981 [+0.4800, +0.5155] |
| null | +0.5000 [+0.4731, +0.5272] | +0.5125 [+0.4814, +0.5430] |
| positive_control | +0.9922 [+0.9910, +0.9933] | +0.9922 [+0.9911, +0.9931] |
| model_minus_persistence | +0.0230 [-0.0200, +0.0663] | -0.0123 [-0.0578, +0.0321] |
| model_minus_linear | -0.0066 [-0.0333, +0.0189] | -0.0155 [-0.0396, +0.0094] |
| model_minus_tree | -0.0036 [-0.0325, +0.0240] | -0.0006 [-0.0282, +0.0267] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.624; top-decile net -0.27 [-14.88, +13.49]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +37.00 | +27.00 |
| 2 | 51694 | +7.40 | -2.60 |
| 3 | 51694 | +12.02 | +2.02 |
| 4 | 51694 | +14.89 | +4.89 |
| 5 | 51694 | +11.11 | +1.11 |
| 6 | 51694 | +3.40 | -6.60 |
| 7 | 51694 | -0.19 | -10.19 |
| 8 | 51694 | -1.01 | -11.01 |
| 9 | 51694 | +4.01 | -5.99 |
| 10 | 51694 | +9.73 | -0.27 |

**late**: monotonicity +0.054; top-decile net -17.25 [-33.02, -0.75]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +24.83 | +14.83 |
| 2 | 60000 | -5.16 | -15.16 |
| 3 | 60000 | -9.37 | -19.37 |
| 4 | 60000 | -9.04 | -19.04 |
| 5 | 60000 | -9.12 | -19.12 |
| 6 | 60000 | -8.49 | -18.49 |
| 7 | 60000 | -7.68 | -17.68 |
| 8 | 60000 | -5.99 | -15.99 |
| 9 | 60000 | -4.69 | -14.69 |
| 10 | 60000 | -7.25 | -17.25 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5107 [+0.4829, +0.5357] | +0.4993 [+0.4702, +0.5296] |
| bbw_hi=True | +0.4974 [+0.4629, +0.5330] | +0.5035 [+0.4738, +0.5349] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4993 [+0.4692, +0.5272] | +0.5023 [+0.4760, +0.5305] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5017 [+0.4597, +0.5426] | +0.5092 [+0.4764, +0.5436] |
| pair=AVAX/USDT | +0.4769 [+0.4373, +0.5166] | +0.4978 [+0.4588, +0.5386] |
| pair=BCH/USDT | +0.5127 [+0.4711, +0.5519] | +0.4914 [+0.4564, +0.5286] |
| pair=DOT/USDT | +0.5000 [+0.4584, +0.5412] | +0.5051 [+0.4704, +0.5415] |
| pair=LINK/USDT | +0.4978 [+0.4599, +0.5357] | +0.5138 [+0.4754, +0.5563] |
| pair=LTC/USDT | +0.5023 [+0.4644, +0.5417] | +0.4930 [+0.4519, +0.5338] |
| pair=NEAR/USDT | +0.4951 [+0.4551, +0.5364] | +0.5246 [+0.4889, +0.5618] |
| pair=SOL/USDT | +0.4868 [+0.4468, +0.5263] | +0.4981 [+0.4590, +0.5395] |
| pair=XRP/USDT | +0.4998 [+0.4577, +0.5410] | +0.4879 [+0.4499, +0.5285] |
| pair=ZEC/USDT | +0.5037 [+0.4654, +0.5422] | +0.4968 [+0.4562, +0.5370] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4993 [+0.4692, +0.5272] | +0.5023 [+0.4760, +0.5305] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5135 [+0.4893, +0.5377] | +0.5074 [+0.4781, +0.5395] |
| volreg_on=True | +0.4976 [+0.4571, +0.5388] | +0.4923 [+0.4546, +0.5295] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| lb_raf/f02 | +0.071041 | False | -0.003285 | unavailable | unavailable |
| lb_raf/f03 | +0.088400 | False | -0.003479 | unavailable | unavailable |
| lb_raf/f04 | +0.080496 | False | -0.015962 | unavailable | unavailable |
| lb_raf/f05 | +0.078625 | False | -0.000992 | unavailable | unavailable |
| lb_raf/f06 | +0.072415 | False | -0.012082 | unavailable | unavailable |
| lb_raf/f07 | +0.082151 | False | -0.023340 | unavailable | unavailable |
| lb_raf/f08 | +0.038828 | False | -0.030474 | unavailable | unavailable |
| lb_raf/f09 | +0.041628 | False | -0.012512 | unavailable | unavailable |
| lb_raf/f10 | +0.037933 | False | +0.035070 | unavailable | unavailable |
| lb_raf/f11 | +0.076850 | False | -0.027101 | unavailable | unavailable |
| lb_raf/f12 | +0.071631 | False | -0.009650 | unavailable | unavailable |
| lb_raf/f13 | +0.062878 | False | +0.002679 | unavailable | unavailable |
| lb_raf/f14 | +0.053850 | False | -0.024999 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 1d9f1e61592e3554; commit 3e651245; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

