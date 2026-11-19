# Model card: nnnc / NNNC_CO_ARO / plan co_aro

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
- replay agreement: co_aro/f02 pass (3465 bars, max diff +0.00000000), co_aro/f03 pass (3850 bars, max diff +0.00000000), co_aro/f04 pass (3850 bars, max diff +0.00000000), co_aro/f05 pass (3850 bars, max diff +0.00000000), co_aro/f06 pass (3850 bars, max diff +0.00000000), co_aro/f07 pass (3850 bars, max diff +0.00000000), co_aro/f08 pass (3850 bars, max diff +0.00000000), co_aro/f09 pass (3850 bars, max diff +0.00000000), co_aro/f10 pass (3850 bars, max diff +0.00000000), co_aro/f11 pass (3850 bars, max diff +0.00000000), co_aro/f12 pass (3850 bars, max diff +0.00000000), co_aro/f13 pass (3850 bars, max diff +0.00000000), co_aro/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['co_aro/f02']
- warm-up parity (share of test bars with incomplete causal-input history): co_aro/f02 0.000, co_aro/f03 0.000, co_aro/f04 0.000, co_aro/f05 0.000, co_aro/f06 0.000, co_aro/f07 0.000, co_aro/f08 0.000, co_aro/f09 0.000, co_aro/f10 0.000, co_aro/f11 0.000, co_aro/f12 0.000, co_aro/f13 0.000, co_aro/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5199 [+0.4983, +0.5425] | +0.5118 [+0.4892, +0.5318] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5273 [+0.5077, +0.5474] | +0.5163 [+0.4958, +0.5354] |
| tree | +0.5240 [+0.4994, +0.5493] | +0.5086 [+0.4826, +0.5321] |
| null | +0.4955 [+0.4735, +0.5180] | +0.5040 [+0.4823, +0.5245] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0341 [-0.0037, +0.0714] | +0.0305 [-0.0089, +0.0699] |
| model_minus_linear | -0.0074 [-0.0242, +0.0091] | -0.0045 [-0.0212, +0.0104] |
| model_minus_tree | -0.0041 [-0.0202, +0.0129] | +0.0033 [-0.0109, +0.0177] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.8020 [+0.7852, +0.8178] | +0.7961 [+0.7821, +0.8096] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9258 [+0.9195, +0.9322] | +0.9260 [+0.9204, +0.9320] |
| tree | +0.9669 [+0.9620, +0.9720] | +0.9604 [+0.9561, +0.9646] |
| null | +0.5325 [+0.5141, +0.5514] | +0.5545 [+0.5382, +0.5703] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.4796 [+0.4498, +0.5078] | +0.5119 [+0.4864, +0.5362] |
| model_minus_linear | -0.1239 [-0.1378, -0.1108] | -0.1299 [-0.1430, -0.1178] |
| model_minus_tree | -0.1649 [-0.1781, -0.1529] | -0.1643 [-0.1762, -0.1535] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.964; top-decile net +44.66 [+15.75, +73.04]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -3.19 | -13.19 |
| 2 | 51694 | +1.00 | -9.00 |
| 3 | 51694 | +1.60 | -8.40 |
| 4 | 51694 | +2.81 | -7.19 |
| 5 | 51694 | +5.16 | -4.84 |
| 6 | 51694 | +5.50 | -4.50 |
| 7 | 51694 | +5.11 | -4.89 |
| 8 | 51694 | +11.24 | +1.24 |
| 9 | 51695 | +14.49 | +4.49 |
| 10 | 51693 | +54.66 | +44.66 |

**late**: monotonicity +0.830; top-decile net +16.28 [-19.33, +50.47]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -9.44 | -19.44 |
| 2 | 60000 | -12.66 | -22.66 |
| 3 | 60001 | -12.98 | -22.98 |
| 4 | 59999 | -14.14 | -24.14 |
| 5 | 60000 | -9.78 | -19.78 |
| 6 | 60000 | -6.38 | -16.38 |
| 7 | 60000 | -3.72 | -13.72 |
| 8 | 60000 | -1.53 | -11.53 |
| 9 | 60000 | +2.41 | -7.59 |
| 10 | 60000 | +26.28 | +16.28 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5085 [+0.4872, +0.5302] | +0.5065 [+0.4854, +0.5272] |
| bbw_hi=True | +0.5281 [+0.4996, +0.5573] | +0.5180 [+0.4903, +0.5436] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5177 [+0.4967, +0.5394] | +0.5110 [+0.4892, +0.5301] |
| candidate=True | +0.5803 [+0.3506, +0.8307] | +0.5128 [+0.3546, +0.6701] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5289 [+0.4995, +0.5595] | +0.5235 [+0.4946, +0.5503] |
| pair=AVAX/USDT | +0.5245 [+0.4942, +0.5548] | +0.4948 [+0.4670, +0.5223] |
| pair=BCH/USDT | +0.5192 [+0.4883, +0.5512] | +0.5308 [+0.5009, +0.5579] |
| pair=DOT/USDT | +0.5135 [+0.4817, +0.5447] | +0.5193 [+0.4927, +0.5458] |
| pair=LINK/USDT | +0.5055 [+0.4753, +0.5353] | +0.5027 [+0.4730, +0.5303] |
| pair=LTC/USDT | +0.5072 [+0.4767, +0.5420] | +0.5157 [+0.4835, +0.5454] |
| pair=NEAR/USDT | +0.5309 [+0.4996, +0.5607] | +0.5172 [+0.4871, +0.5435] |
| pair=SOL/USDT | +0.5144 [+0.4815, +0.5472] | +0.4898 [+0.4603, +0.5164] |
| pair=XRP/USDT | +0.5311 [+0.4979, +0.5663] | +0.5176 [+0.4875, +0.5463] |
| pair=ZEC/USDT | +0.5478 [+0.5187, +0.5770] | +0.5132 [+0.4833, +0.5426] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5199 [+0.4983, +0.5425] | +0.5118 [+0.4892, +0.5318] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5090 [+0.4877, +0.5303] | +0.5096 [+0.4873, +0.5304] |
| volreg_on=True | +0.5248 [+0.4945, +0.5570] | +0.5184 [+0.4874, +0.5496] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| co_aro/f02 | +0.052630 | False | +0.005829 | unavailable | unavailable |
| co_aro/f03 | +0.070785 | False | +0.013611 | unavailable | unavailable |
| co_aro/f04 | +0.060776 | False | +0.017386 | unavailable | unavailable |
| co_aro/f05 | +0.071296 | False | +0.015029 | unavailable | unavailable |
| co_aro/f06 | +0.071710 | False | +0.014339 | unavailable | unavailable |
| co_aro/f07 | +0.083670 | False | +0.021405 | unavailable | unavailable |
| co_aro/f08 | +0.055906 | False | +0.023586 | unavailable | unavailable |
| co_aro/f09 | +0.070682 | False | +0.012986 | unavailable | unavailable |
| co_aro/f10 | +0.078115 | False | -0.001689 | unavailable | unavailable |
| co_aro/f11 | +0.049619 | False | +0.038099 | unavailable | unavailable |
| co_aro/f12 | +0.073044 | False | +0.004592 | unavailable | unavailable |
| co_aro/f13 | +0.068104 | False | +0.005251 | unavailable | unavailable |
| co_aro/f14 | +0.053879 | False | +0.008612 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 11190c5b57867a61; commit 12a1e716; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

