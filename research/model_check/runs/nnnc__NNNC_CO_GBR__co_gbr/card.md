# Model card: nnnc / NNNC_CO_GBR / plan co_gbr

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
- replay agreement: co_gbr/f02 pass (3465 bars, max diff +0.00000000), co_gbr/f03 pass (3850 bars, max diff +0.00000000), co_gbr/f04 pass (3850 bars, max diff +0.00000000), co_gbr/f05 pass (3850 bars, max diff +0.00000000), co_gbr/f06 pass (3850 bars, max diff +0.00000000), co_gbr/f07 pass (3850 bars, max diff +0.00000000), co_gbr/f08 pass (3850 bars, max diff +0.00000000), co_gbr/f09 pass (3850 bars, max diff +0.00000000), co_gbr/f10 pass (3850 bars, max diff +0.00000000), co_gbr/f11 pass (3850 bars, max diff +0.00000000), co_gbr/f12 pass (3850 bars, max diff +0.00000000), co_gbr/f13 pass (3850 bars, max diff +0.00000000), co_gbr/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['co_gbr/f02', 'co_gbr/f03', 'co_gbr/f04', 'co_gbr/f05', 'co_gbr/f06', 'co_gbr/f07', 'co_gbr/f08', 'co_gbr/f09', 'co_gbr/f10', 'co_gbr/f11', 'co_gbr/f12', 'co_gbr/f13', 'co_gbr/f14']
- warm-up parity (share of test bars with incomplete causal-input history): co_gbr/f02 0.000, co_gbr/f03 0.000, co_gbr/f04 0.000, co_gbr/f05 0.000, co_gbr/f06 0.000, co_gbr/f07 0.000, co_gbr/f08 0.000, co_gbr/f09 0.000, co_gbr/f10 0.000, co_gbr/f11 0.000, co_gbr/f12 0.000, co_gbr/f13 0.000, co_gbr/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5131 [+0.4838, +0.5434] | +0.5138 [+0.4884, +0.5357] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5131 [+0.4971, +0.5301] | +0.5101 [+0.4990, +0.5209] |
| tree | +0.5144 [+0.4917, +0.5398] | +0.5057 [+0.4886, +0.5218] |
| null | +0.4963 [+0.4675, +0.5245] | +0.5049 [+0.4801, +0.5286] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0273 [-0.0148, +0.0701] | +0.0325 [-0.0084, +0.0732] |
| model_minus_linear | -0.0000 [-0.0166, +0.0166] | +0.0037 [-0.0171, +0.0222] |
| model_minus_tree | -0.0013 [-0.0160, +0.0127] | +0.0081 [-0.0083, +0.0235] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.8133 [+0.7964, +0.8299] | +0.7973 [+0.7848, +0.8092] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.6746 [+0.6623, +0.6865] | +0.6606 [+0.6513, +0.6704] |
| tree | +0.7350 [+0.7200, +0.7494] | +0.7090 [+0.6964, +0.7215] |
| null | +0.5413 [+0.5188, +0.5640] | +0.5699 [+0.5542, +0.5864] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.4909 [+0.4602, +0.5200] | +0.5131 [+0.4884, +0.5374] |
| model_minus_linear | +0.1387 [+0.1294, +0.1474] | +0.1367 [+0.1283, +0.1445] |
| model_minus_tree | +0.0783 [+0.0697, +0.0864] | +0.0883 [+0.0793, +0.0965] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.685; top-decile net +52.04 [+22.56, +82.72]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +2.10 | -7.91 |
| 2 | 51694 | +2.42 | -7.58 |
| 3 | 51694 | +0.79 | -9.21 |
| 4 | 51694 | -0.90 | -10.90 |
| 5 | 51694 | +0.84 | -9.16 |
| 6 | 51694 | +2.24 | -7.76 |
| 7 | 51694 | +2.23 | -7.77 |
| 8 | 51694 | +7.60 | -2.40 |
| 9 | 51694 | +19.00 | +9.00 |
| 10 | 51694 | +62.04 | +52.04 |

**late**: monotonicity +0.782; top-decile net +29.66 [-3.04, +61.75]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -15.24 | -25.24 |
| 2 | 60000 | -14.84 | -24.84 |
| 3 | 60000 | -13.02 | -23.02 |
| 4 | 60000 | -12.40 | -22.40 |
| 5 | 60001 | -13.27 | -23.27 |
| 6 | 60000 | -16.69 | -26.69 |
| 7 | 59999 | -4.77 | -14.77 |
| 8 | 60000 | -0.49 | -10.49 |
| 9 | 60000 | +9.13 | -0.87 |
| 10 | 60000 | +39.66 | +29.66 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4945 [+0.4647, +0.5249] | +0.5050 [+0.4783, +0.5308] |
| bbw_hi=True | +0.5256 [+0.4929, +0.5595] | +0.5228 [+0.4944, +0.5488] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5112 [+0.4833, +0.5400] | +0.5129 [+0.4882, +0.5345] |
| candidate=True | +0.5264 [+0.4166, +0.6560] | +0.4996 [+0.4461, +0.5543] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5196 [+0.4866, +0.5529] | +0.5239 [+0.4965, +0.5498] |
| pair=AVAX/USDT | +0.5122 [+0.4705, +0.5544] | +0.5046 [+0.4718, +0.5346] |
| pair=BCH/USDT | +0.5220 [+0.4887, +0.5576] | +0.5203 [+0.4925, +0.5464] |
| pair=DOT/USDT | +0.5038 [+0.4654, +0.5458] | +0.5256 [+0.4957, +0.5542] |
| pair=LINK/USDT | +0.4946 [+0.4561, +0.5320] | +0.4876 [+0.4510, +0.5208] |
| pair=LTC/USDT | +0.5082 [+0.4682, +0.5476] | +0.5030 [+0.4667, +0.5363] |
| pair=NEAR/USDT | +0.5187 [+0.4804, +0.5601] | +0.5340 [+0.5068, +0.5598] |
| pair=SOL/USDT | +0.4981 [+0.4576, +0.5376] | +0.5028 [+0.4661, +0.5368] |
| pair=XRP/USDT | +0.5126 [+0.4731, +0.5536] | +0.5106 [+0.4743, +0.5438] |
| pair=ZEC/USDT | +0.5505 [+0.5226, +0.5804] | +0.5321 [+0.4961, +0.5673] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5131 [+0.4838, +0.5434] | +0.5138 [+0.4884, +0.5357] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4967 [+0.4657, +0.5276] | +0.5142 [+0.4873, +0.5396] |
| volreg_on=True | +0.5220 [+0.4842, +0.5611] | +0.5171 [+0.4822, +0.5514] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| co_gbr/f02 | +0.016734 | False | +0.032113 | unavailable | unavailable |
| co_gbr/f03 | +0.025294 | False | +0.060465 | unavailable | unavailable |
| co_gbr/f04 | +0.026293 | False | +0.036395 | unavailable | unavailable |
| co_gbr/f05 | +0.022842 | False | +0.079228 | unavailable | unavailable |
| co_gbr/f06 | +0.028024 | False | +0.112180 | unavailable | unavailable |
| co_gbr/f07 | +0.029463 | False | +0.077067 | unavailable | unavailable |
| co_gbr/f08 | +0.028461 | False | +0.064133 | unavailable | unavailable |
| co_gbr/f09 | +0.024985 | False | +0.073536 | unavailable | unavailable |
| co_gbr/f10 | +0.024032 | False | +0.038164 | unavailable | unavailable |
| co_gbr/f11 | +0.029466 | False | +0.106622 | unavailable | unavailable |
| co_gbr/f12 | +0.027842 | False | +0.038805 | unavailable | unavailable |
| co_gbr/f13 | +0.027374 | False | +0.014967 | unavailable | unavailable |
| co_gbr/f14 | +0.024599 | False | +0.082478 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha eb02f778d363028d; commit 84612a44; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

