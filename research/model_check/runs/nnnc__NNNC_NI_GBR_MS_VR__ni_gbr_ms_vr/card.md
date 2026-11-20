# Model card: nnnc / NNNC_NI_GBR_MS_VR / plan ni_gbr_ms_vr

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | yes |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: ni_gbr_ms_vr/f02 pass (3465 bars, max diff +0.00000000), ni_gbr_ms_vr/f03 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f04 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f05 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f06 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f07 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f08 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f09 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f10 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f11 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f12 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f13 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_vr/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ni_gbr_ms_vr/f02', 'ni_gbr_ms_vr/f03', 'ni_gbr_ms_vr/f04', 'ni_gbr_ms_vr/f05', 'ni_gbr_ms_vr/f06', 'ni_gbr_ms_vr/f07', 'ni_gbr_ms_vr/f08', 'ni_gbr_ms_vr/f09', 'ni_gbr_ms_vr/f10', 'ni_gbr_ms_vr/f11', 'ni_gbr_ms_vr/f12', 'ni_gbr_ms_vr/f13', 'ni_gbr_ms_vr/f14']
- warm-up parity (share of test bars with incomplete causal-input history): ni_gbr_ms_vr/f02 0.000, ni_gbr_ms_vr/f03 0.000, ni_gbr_ms_vr/f04 0.000, ni_gbr_ms_vr/f05 0.000, ni_gbr_ms_vr/f06 0.000, ni_gbr_ms_vr/f07 0.000, ni_gbr_ms_vr/f08 0.000, ni_gbr_ms_vr/f09 0.000, ni_gbr_ms_vr/f10 0.000, ni_gbr_ms_vr/f11 0.000, ni_gbr_ms_vr/f12 0.000, ni_gbr_ms_vr/f13 0.000, ni_gbr_ms_vr/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5276 [+0.5059, +0.5486] | +0.5079 [+0.4803, +0.5346] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5184 [+0.4904, +0.5479] | +0.5132 [+0.4863, +0.5392] |
| tree | +0.5192 [+0.4856, +0.5567] | +0.5068 [+0.4760, +0.5348] |
| null | +0.5065 [+0.4858, +0.5293] | +0.4980 [+0.4696, +0.5243] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0418 [+0.0002, +0.0825] | +0.0266 [-0.0184, +0.0726] |
| model_minus_linear | +0.0092 [-0.0132, +0.0302] | -0.0052 [-0.0350, +0.0236] |
| model_minus_tree | +0.0084 [-0.0199, +0.0349] | +0.0011 [-0.0264, +0.0299] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9611 [+0.9557, +0.9665] | +0.9563 [+0.9516, +0.9611] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.7070 [+0.6885, +0.7243] | +0.6844 [+0.6680, +0.7006] |
| tree | +0.7527 [+0.7336, +0.7706] | +0.7217 [+0.7043, +0.7387] |
| null | +0.5321 [+0.5119, +0.5528] | +0.5762 [+0.5580, +0.5944] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6387 [+0.6125, +0.6641] | +0.6721 [+0.6495, +0.6940] |
| model_minus_linear | +0.2542 [+0.2389, +0.2693] | +0.2719 [+0.2581, +0.2857] |
| model_minus_tree | +0.2085 [+0.1937, +0.2236] | +0.2346 [+0.2203, +0.2495] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.842; top-decile net +60.32 [+29.93, +89.81]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +4.41 | -5.59 |
| 2 | 51694 | -4.34 | -14.35 |
| 3 | 51694 | -3.89 | -13.89 |
| 4 | 51694 | -1.54 | -11.54 |
| 5 | 51694 | +0.30 | -9.70 |
| 6 | 51694 | +6.21 | -3.79 |
| 7 | 51694 | +6.24 | -3.76 |
| 8 | 51694 | +4.82 | -5.18 |
| 9 | 51694 | +15.86 | +5.86 |
| 10 | 51694 | +70.32 | +60.32 |

**late**: monotonicity +0.673; top-decile net +14.25 [-19.39, +46.79]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -17.44 | -27.44 |
| 2 | 60000 | -7.50 | -17.50 |
| 3 | 60000 | -5.80 | -15.80 |
| 4 | 60000 | -4.72 | -14.72 |
| 5 | 60000 | -4.72 | -14.72 |
| 6 | 60000 | -6.79 | -16.79 |
| 7 | 60000 | -4.70 | -14.70 |
| 8 | 60000 | -9.95 | -19.95 |
| 9 | 60000 | -4.57 | -14.57 |
| 10 | 60000 | +24.25 | +14.25 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5220 [+0.4970, +0.5462] | +0.5007 [+0.4603, +0.5406] |
| bbw_hi=True | +0.5300 [+0.5033, +0.5554] | +0.5169 [+0.4883, +0.5425] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5276 [+0.5059, +0.5486] | +0.5079 [+0.4803, +0.5345] |
| candidate=True | unavailable | +0.5906 [+0.3742, +0.8025] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5305 [+0.5037, +0.5576] | +0.5116 [+0.4810, +0.5403] |
| pair=AVAX/USDT | +0.5260 [+0.4963, +0.5534] | +0.5034 [+0.4700, +0.5353] |
| pair=BCH/USDT | +0.5370 [+0.5081, +0.5667] | +0.5193 [+0.4853, +0.5511] |
| pair=DOT/USDT | +0.5235 [+0.4954, +0.5506] | +0.5113 [+0.4794, +0.5430] |
| pair=LINK/USDT | +0.5071 [+0.4766, +0.5360] | +0.4908 [+0.4550, +0.5243] |
| pair=LTC/USDT | +0.5248 [+0.4943, +0.5545] | +0.5073 [+0.4711, +0.5436] |
| pair=NEAR/USDT | +0.5352 [+0.5065, +0.5639] | +0.5195 [+0.4894, +0.5488] |
| pair=SOL/USDT | +0.5262 [+0.4967, +0.5551] | +0.4925 [+0.4571, +0.5257] |
| pair=XRP/USDT | +0.5313 [+0.5021, +0.5611] | +0.5041 [+0.4667, +0.5391] |
| pair=ZEC/USDT | +0.5512 [+0.5262, +0.5769] | +0.5202 [+0.4905, +0.5496] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5276 [+0.5059, +0.5486] | +0.5079 [+0.4803, +0.5346] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5163 [+0.4928, +0.5396] | +0.5075 [+0.4747, +0.5418] |
| volreg_on=True | +0.5361 [+0.5030, +0.5676] | +0.5125 [+0.4739, +0.5490] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ni_gbr_ms_vr/f02 | +0.196170 | False | +0.006530 | unavailable | unavailable |
| ni_gbr_ms_vr/f03 | +0.250706 | False | +0.005642 | unavailable | unavailable |
| ni_gbr_ms_vr/f04 | +0.279445 | False | +0.006823 | unavailable | unavailable |
| ni_gbr_ms_vr/f05 | +0.258735 | False | +0.006540 | unavailable | unavailable |
| ni_gbr_ms_vr/f06 | +0.266401 | False | +0.007902 | unavailable | unavailable |
| ni_gbr_ms_vr/f07 | +0.296696 | False | +0.007947 | unavailable | unavailable |
| ni_gbr_ms_vr/f08 | +0.309978 | False | +0.000410 | unavailable | unavailable |
| ni_gbr_ms_vr/f09 | +0.265882 | False | +0.004102 | unavailable | unavailable |
| ni_gbr_ms_vr/f10 | +0.250657 | False | +0.000855 | unavailable | unavailable |
| ni_gbr_ms_vr/f11 | +0.297903 | False | +0.003941 | unavailable | unavailable |
| ni_gbr_ms_vr/f12 | +0.277254 | False | +0.004413 | unavailable | unavailable |
| ni_gbr_ms_vr/f13 | +0.243999 | False | -0.000948 | unavailable | unavailable |
| ni_gbr_ms_vr/f14 | +0.212876 | False | +0.005905 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 05d49613a2e1123c; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

