# Model card: nnnc / NNNC_WR_ARO / plan wr_aro_sz

## Verdict (trading): **MODEL_FAIL**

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
- replay agreement: wr_aro_sz/f02 pass (3465 bars, max diff +0.00000000), wr_aro_sz/f03 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f04 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f05 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f06 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f07 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f08 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f09 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f10 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f11 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f12 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f13 pass (3850 bars, max diff +0.00000000), wr_aro_sz/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['wr_aro_sz/f02']
- warm-up parity (share of test bars with incomplete causal-input history): wr_aro_sz/f02 0.000, wr_aro_sz/f03 0.000, wr_aro_sz/f04 0.000, wr_aro_sz/f05 0.000, wr_aro_sz/f06 0.000, wr_aro_sz/f07 0.000, wr_aro_sz/f08 0.000, wr_aro_sz/f09 0.000, wr_aro_sz/f10 0.000, wr_aro_sz/f11 0.000, wr_aro_sz/f12 0.000, wr_aro_sz/f13 0.000, wr_aro_sz/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5141 [+0.5000, +0.5280] | +0.5154 [+0.5018, +0.5281] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5273 [+0.5077, +0.5474] | +0.5163 [+0.4958, +0.5354] |
| tree | +0.5240 [+0.4994, +0.5493] | +0.5086 [+0.4826, +0.5321] |
| null | +0.5022 [+0.4887, +0.5158] | +0.5065 [+0.4934, +0.5191] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0284 [-0.0081, +0.0625] | +0.0340 [-0.0014, +0.0707] |
| model_minus_linear | -0.0132 [-0.0290, +0.0028] | -0.0010 [-0.0145, +0.0125] |
| model_minus_tree | -0.0098 [-0.0363, +0.0162] | +0.0068 [-0.0163, +0.0303] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6929 [+0.6809, +0.7059] | +0.6622 [+0.6524, +0.6718] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9258 [+0.9195, +0.9322] | +0.9260 [+0.9204, +0.9320] |
| tree | +0.9669 [+0.9620, +0.9720] | +0.9604 [+0.9561, +0.9646] |
| null | +0.5106 [+0.4980, +0.5225] | +0.5056 [+0.4939, +0.5170] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.3705 [+0.3459, +0.3948] | +0.3780 [+0.3581, +0.3974] |
| model_minus_linear | -0.2329 [-0.2441, -0.2207] | -0.2638 [-0.2746, -0.2537] |
| model_minus_tree | -0.2740 [-0.2830, -0.2643] | -0.2983 [-0.3066, -0.2906] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.733; top-decile net +2.48 [-17.62, +22.41]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +3.33 | -6.67 |
| 2 | 51694 | +0.10 | -9.90 |
| 3 | 51694 | -2.84 | -12.84 |
| 4 | 51694 | +2.26 | -7.74 |
| 5 | 51694 | +7.26 | -2.74 |
| 6 | 51694 | +19.15 | +9.15 |
| 7 | 51695 | +16.66 | +6.66 |
| 8 | 51693 | +22.10 | +12.10 |
| 9 | 51694 | +17.87 | +7.87 |
| 10 | 51694 | +12.48 | +2.48 |

**late**: monotonicity +0.915; top-decile net +1.74 [-17.00, +19.73]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -16.82 | -26.82 |
| 2 | 60000 | -6.04 | -16.05 |
| 3 | 60000 | -8.98 | -18.98 |
| 4 | 60000 | -13.57 | -23.57 |
| 5 | 60000 | -7.32 | -17.32 |
| 6 | 60000 | -4.72 | -14.72 |
| 7 | 60000 | +0.04 | -9.96 |
| 8 | 60001 | +0.48 | -9.52 |
| 9 | 59999 | +3.25 | -6.75 |
| 10 | 60000 | +11.74 | +1.74 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5118 [+0.4981, +0.5265] | +0.5133 [+0.4992, +0.5263] |
| bbw_hi=True | +0.5225 [+0.5016, +0.5442] | +0.5177 [+0.4966, +0.5382] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5134 [+0.4997, +0.5271] | +0.5148 [+0.5014, +0.5274] |
| candidate=True | +0.5290 [+0.3877, +0.6728] | +0.5742 [+0.4591, +0.6767] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5194 [+0.4962, +0.5421] | +0.5208 [+0.4995, +0.5409] |
| pair=AVAX/USDT | +0.5084 [+0.4853, +0.5307] | +0.4959 [+0.4766, +0.5155] |
| pair=BCH/USDT | +0.5226 [+0.5006, +0.5448] | +0.5226 [+0.5018, +0.5417] |
| pair=DOT/USDT | +0.5096 [+0.4878, +0.5304] | +0.5178 [+0.4977, +0.5386] |
| pair=LINK/USDT | +0.4947 [+0.4722, +0.5164] | +0.5103 [+0.4887, +0.5301] |
| pair=LTC/USDT | +0.5110 [+0.4900, +0.5320] | +0.5137 [+0.4937, +0.5337] |
| pair=NEAR/USDT | +0.5173 [+0.4950, +0.5403] | +0.5324 [+0.5112, +0.5527] |
| pair=SOL/USDT | +0.5002 [+0.4766, +0.5240] | +0.4925 [+0.4717, +0.5121] |
| pair=XRP/USDT | +0.5250 [+0.5029, +0.5456] | +0.5135 [+0.4921, +0.5332] |
| pair=ZEC/USDT | +0.5367 [+0.5148, +0.5569] | +0.5325 [+0.5095, +0.5552] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5141 [+0.5000, +0.5280] | +0.5154 [+0.5018, +0.5281] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5125 [+0.4962, +0.5284] | +0.5211 [+0.5049, +0.5356] |
| volreg_on=True | +0.5150 [+0.4921, +0.5356] | +0.5075 [+0.4868, +0.5293] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| wr_aro_sz/f02 | +0.259664 | False | +0.001788 | unavailable | unavailable |
| wr_aro_sz/f03 | +0.270211 | False | +0.001651 | unavailable | unavailable |
| wr_aro_sz/f04 | +0.272800 | False | +0.003090 | unavailable | unavailable |
| wr_aro_sz/f05 | +0.265738 | False | +0.005040 | unavailable | unavailable |
| wr_aro_sz/f06 | +0.268413 | False | +0.004868 | unavailable | unavailable |
| wr_aro_sz/f07 | +0.273348 | False | +0.000791 | unavailable | unavailable |
| wr_aro_sz/f08 | +0.268487 | False | +0.001280 | unavailable | unavailable |
| wr_aro_sz/f09 | +0.272749 | False | +0.002737 | unavailable | unavailable |
| wr_aro_sz/f10 | +0.275863 | False | +0.004493 | unavailable | unavailable |
| wr_aro_sz/f11 | +0.272679 | False | +0.002240 | unavailable | unavailable |
| wr_aro_sz/f12 | +0.270295 | False | +0.002160 | unavailable | unavailable |
| wr_aro_sz/f13 | +0.269742 | False | +0.002497 | unavailable | unavailable |
| wr_aro_sz/f14 | +0.272566 | False | -0.000072 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha b58c78e7ec6fae90; commit 12a1e716; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

