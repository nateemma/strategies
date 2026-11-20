# Model card: nnnc / NNNC_NI_GBR_NULL / plan ni_gbr_null

## Verdict (trading): **MODEL_FAIL**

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
- replay agreement: ni_gbr_null/f02 pass (3465 bars, max diff +0.00000000), ni_gbr_null/f03 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f04 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f05 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f06 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f07 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f08 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f09 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f10 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f11 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f12 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f13 pass (3850 bars, max diff +0.00000000), ni_gbr_null/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ni_gbr_null/f02', 'ni_gbr_null/f03', 'ni_gbr_null/f04', 'ni_gbr_null/f05', 'ni_gbr_null/f06', 'ni_gbr_null/f07', 'ni_gbr_null/f08', 'ni_gbr_null/f09', 'ni_gbr_null/f10', 'ni_gbr_null/f11', 'ni_gbr_null/f12', 'ni_gbr_null/f13', 'ni_gbr_null/f14']
- warm-up parity (share of test bars with incomplete causal-input history): ni_gbr_null/f02 0.000, ni_gbr_null/f03 0.000, ni_gbr_null/f04 0.000, ni_gbr_null/f05 0.000, ni_gbr_null/f06 0.000, ni_gbr_null/f07 0.000, ni_gbr_null/f08 0.000, ni_gbr_null/f09 0.000, ni_gbr_null/f10 0.000, ni_gbr_null/f11 0.000, ni_gbr_null/f12 0.000, ni_gbr_null/f13 0.000, ni_gbr_null/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5168 [+0.4905, +0.5437] | +0.5086 [+0.4830, +0.5334] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5131 [+0.4971, +0.5301] | +0.5101 [+0.4990, +0.5209] |
| tree | +0.5144 [+0.4917, +0.5398] | +0.5057 [+0.4886, +0.5218] |
| null | +0.4994 [+0.4743, +0.5259] | +0.5041 [+0.4805, +0.5282] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0310 [-0.0141, +0.0734] | +0.0273 [-0.0192, +0.0724] |
| model_minus_linear | +0.0037 [-0.0142, +0.0216] | -0.0014 [-0.0219, +0.0199] |
| model_minus_tree | +0.0024 [-0.0167, +0.0217] | +0.0030 [-0.0174, +0.0243] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9615 [+0.9558, +0.9672] | +0.9569 [+0.9525, +0.9615] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.6746 [+0.6623, +0.6865] | +0.6606 [+0.6513, +0.6704] |
| tree | +0.7350 [+0.7200, +0.7494] | +0.7090 [+0.6964, +0.7215] |
| null | +0.5222 [+0.5023, +0.5415] | +0.5567 [+0.5396, +0.5741] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6391 [+0.6128, +0.6642] | +0.6727 [+0.6504, +0.6946] |
| model_minus_linear | +0.2869 [+0.2777, +0.2958] | +0.2963 [+0.2889, +0.3034] |
| model_minus_tree | +0.2265 [+0.2162, +0.2378] | +0.2479 [+0.2379, +0.2579] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.721; top-decile net +59.34 [+28.06, +89.15]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +6.38 | -3.62 |
| 2 | 51694 | -6.64 | -16.64 |
| 3 | 51694 | -4.04 | -14.04 |
| 4 | 51694 | -2.39 | -12.39 |
| 5 | 51694 | +2.75 | -7.25 |
| 6 | 51694 | +4.54 | -5.46 |
| 7 | 51694 | +6.85 | -3.15 |
| 8 | 51694 | +6.01 | -3.98 |
| 9 | 51694 | +15.56 | +5.56 |
| 10 | 51694 | +69.34 | +59.34 |

**late**: monotonicity +0.406; top-decile net +13.38 [-19.15, +45.21]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -13.15 | -23.15 |
| 2 | 60000 | -8.77 | -18.77 |
| 3 | 60000 | -5.10 | -15.10 |
| 4 | 60000 | -3.36 | -13.36 |
| 5 | 60000 | -5.40 | -15.40 |
| 6 | 60000 | -5.24 | -15.24 |
| 7 | 60000 | -9.32 | -19.32 |
| 8 | 60000 | -10.63 | -20.63 |
| 9 | 60000 | -4.35 | -14.35 |
| 10 | 60000 | +23.38 | +13.38 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4981 [+0.4614, +0.5372] | +0.5040 [+0.4691, +0.5385] |
| bbw_hi=True | +0.5261 [+0.5002, +0.5515] | +0.5170 [+0.4905, +0.5413] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5168 [+0.4905, +0.5437] | +0.5086 [+0.4830, +0.5334] |
| candidate=True | +0.6104 [+0.1032, +1.1996] | +0.5152 [+0.2376, +0.8057] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5214 [+0.4912, +0.5522] | +0.5105 [+0.4801, +0.5395] |
| pair=AVAX/USDT | +0.5125 [+0.4781, +0.5441] | +0.5056 [+0.4714, +0.5381] |
| pair=BCH/USDT | +0.5274 [+0.4948, +0.5604] | +0.5146 [+0.4835, +0.5450] |
| pair=DOT/USDT | +0.5113 [+0.4771, +0.5463] | +0.5056 [+0.4764, +0.5354] |
| pair=LINK/USDT | +0.5043 [+0.4686, +0.5399] | +0.4979 [+0.4626, +0.5321] |
| pair=LTC/USDT | +0.5014 [+0.4619, +0.5421] | +0.5098 [+0.4735, +0.5435] |
| pair=NEAR/USDT | +0.5263 [+0.4966, +0.5567] | +0.5144 [+0.4857, +0.5430] |
| pair=SOL/USDT | +0.5184 [+0.4837, +0.5524] | +0.4996 [+0.4644, +0.5341] |
| pair=XRP/USDT | +0.5140 [+0.4773, +0.5541] | +0.5080 [+0.4711, +0.5443] |
| pair=ZEC/USDT | +0.5447 [+0.5181, +0.5711] | +0.5253 [+0.4956, +0.5558] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5168 [+0.4905, +0.5437] | +0.5086 [+0.4830, +0.5334] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4982 [+0.4660, +0.5323] | +0.5052 [+0.4731, +0.5360] |
| volreg_on=True | +0.5316 [+0.4984, +0.5645] | +0.5163 [+0.4827, +0.5499] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ni_gbr_null/f02 | +0.192366 | False | +0.007082 | unavailable | unavailable |
| ni_gbr_null/f03 | +0.251580 | False | +0.005408 | unavailable | unavailable |
| ni_gbr_null/f04 | +0.282857 | False | +0.006633 | unavailable | unavailable |
| ni_gbr_null/f05 | +0.259038 | False | +0.006609 | unavailable | unavailable |
| ni_gbr_null/f06 | +0.267395 | False | +0.007758 | unavailable | unavailable |
| ni_gbr_null/f07 | +0.299491 | False | +0.007653 | unavailable | unavailable |
| ni_gbr_null/f08 | +0.314556 | False | +0.000538 | unavailable | unavailable |
| ni_gbr_null/f09 | +0.265621 | False | +0.003786 | unavailable | unavailable |
| ni_gbr_null/f10 | +0.254324 | False | +0.000800 | unavailable | unavailable |
| ni_gbr_null/f11 | +0.300716 | False | +0.004029 | unavailable | unavailable |
| ni_gbr_null/f12 | +0.283890 | False | +0.004171 | unavailable | unavailable |
| ni_gbr_null/f13 | +0.242089 | False | -0.001004 | unavailable | unavailable |
| ni_gbr_null/f14 | +0.213425 | False | +0.005923 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha c491229aa43a9072; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

