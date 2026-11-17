# Model card: nnpredict / NNP_TGT_RAW16 / plan tgt_raw16

## Verdict (predict_gain): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | yes |
| early_ci_above_chance | yes |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | yes |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: tgt_raw16/f02 pass (3465 bars, max diff +0.00000000), tgt_raw16/f03 pass (3850 bars, max diff +0.00000000), tgt_raw16/f04 pass (3850 bars, max diff +0.00000000), tgt_raw16/f05 pass (3850 bars, max diff +0.00000000), tgt_raw16/f06 pass (3850 bars, max diff +0.00000000), tgt_raw16/f07 pass (3850 bars, max diff +0.00000000), tgt_raw16/f08 pass (3850 bars, max diff +0.00000000), tgt_raw16/f09 pass (3850 bars, max diff +0.00000000), tgt_raw16/f10 pass (3850 bars, max diff +0.00000000), tgt_raw16/f11 pass (3850 bars, max diff +0.00000000), tgt_raw16/f12 pass (3850 bars, max diff +0.00000000), tgt_raw16/f13 pass (3850 bars, max diff +0.00000000), tgt_raw16/f14 pass (3850 bars, max diff +0.00000000), tgt_raw16_f15/f15 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['tgt_raw16/f02']
- warm-up parity (share of test bars with incomplete causal-input history): tgt_raw16/f02 0.314, tgt_raw16/f03 0.326, tgt_raw16/f04 0.326, tgt_raw16/f05 0.326, tgt_raw16/f06 0.326, tgt_raw16/f07 0.326, tgt_raw16/f08 0.326, tgt_raw16/f09 0.326, tgt_raw16/f10 0.326, tgt_raw16/f11 0.326, tgt_raw16/f12 0.326, tgt_raw16/f13 0.326, tgt_raw16/f14 0.345, tgt_raw16_f15/f15 0.419

### Skill vs realised forward return (rank_ic, 95% CI)

| scorer | already_read | early | late |
|---|---|---|---|
| model | +0.0539 [+0.0207, +0.0890] | +0.0586 [+0.0457, +0.0723] | +0.0706 [+0.0577, +0.0836] |
| persistence | -0.0309 [-0.0805, +0.0171] | -0.0624 [-0.0776, -0.0475] | -0.0383 [-0.0544, -0.0219] |
| linear | +0.0414 [+0.0051, +0.0793] | +0.0654 [+0.0529, +0.0778] | +0.0677 [+0.0537, +0.0815] |
| tree | +0.0442 [+0.0088, +0.0823] | +0.0710 [+0.0593, +0.0833] | +0.0706 [+0.0570, +0.0839] |
| null | +0.0290 [+0.0001, +0.0573] | +0.0032 [-0.0097, +0.0156] | +0.0092 [-0.0027, +0.0214] |
| positive_control | +0.2832 [+0.2722, +0.2942] | +0.2771 [+0.2725, +0.2817] | +0.2815 [+0.2775, +0.2857] |
| model_minus_persistence | +0.0848 [+0.0086, +0.1656] | +0.1211 [+0.0950, +0.1482] | +0.1089 [+0.0805, +0.1363] |
| model_minus_linear | +0.0124 [-0.0055, +0.0295] | -0.0067 [-0.0119, -0.0015] | +0.0029 [-0.0026, +0.0084] |
| model_minus_tree | +0.0097 [-0.0061, +0.0242] | -0.0124 [-0.0178, -0.0069] | -0.0000 [-0.0048, +0.0049] |

### Skill vs own target (rank_ic, 95% CI)

| scorer | already_read | early | late |
|---|---|---|---|
| model | +0.0840 [+0.0490, +0.1199] | +0.0930 [+0.0791, +0.1075] | +0.1115 [+0.0979, +0.1247] |
| persistence | -0.0483 [-0.0932, -0.0031] | -0.0860 [-0.0998, -0.0721] | -0.0653 [-0.0799, -0.0500] |
| linear | +0.0654 [+0.0264, +0.1040] | +0.1052 [+0.0923, +0.1182] | +0.1079 [+0.0934, +0.1216] |
| tree | +0.0730 [+0.0356, +0.1119] | +0.1130 [+0.1003, +0.1255] | +0.1132 [+0.0992, +0.1271] |
| null | +0.0309 [+0.0000, +0.0609] | +0.0023 [-0.0112, +0.0146] | +0.0123 [+0.0002, +0.0246] |
| positive_control | +0.3092 [+0.2985, +0.3201] | +0.3052 [+0.3008, +0.3095] | +0.3073 [+0.3036, +0.3111] |
| model_minus_persistence | +0.1323 [+0.0549, +0.2107] | +0.1790 [+0.1522, +0.2060] | +0.1768 [+0.1490, +0.2035] |
| model_minus_linear | +0.0186 [+0.0005, +0.0353] | -0.0122 [-0.0177, -0.0068] | +0.0036 [-0.0017, +0.0089] |
| model_minus_tree | +0.0110 [-0.0048, +0.0256] | -0.0200 [-0.0259, -0.0142] | -0.0018 [-0.0064, +0.0031] |

### Economic shape (mean realised forward return per prediction decile, bp)

**already_read**: monotonicity +0.879; top-decile net -2.31 [-21.17, +18.48]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 6720 | -23.45 | -33.45 |
| 2 | 6720 | -7.37 | -17.37 |
| 3 | 6720 | -6.61 | -16.61 |
| 4 | 6720 | -8.72 | -18.72 |
| 5 | 6720 | -2.50 | -12.50 |
| 6 | 6720 | -5.02 | -15.02 |
| 7 | 6720 | -5.96 | -15.96 |
| 8 | 6720 | -3.22 | -13.22 |
| 9 | 6720 | +4.99 | -5.01 |
| 10 | 6720 | +7.69 | -2.31 |

**early**: monotonicity +0.988; top-decile net +10.77 [+1.12, +19.81]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -5.00 | -15.00 |
| 2 | 51694 | -2.50 | -12.50 |
| 3 | 51694 | -4.87 | -14.87 |
| 4 | 51694 | -2.42 | -12.41 |
| 5 | 51694 | -1.40 | -11.40 |
| 6 | 51694 | +1.72 | -8.28 |
| 7 | 51694 | +2.19 | -7.81 |
| 8 | 51694 | +8.62 | -1.38 |
| 9 | 51694 | +16.80 | +6.80 |
| 10 | 51694 | +20.77 | +10.77 |

**late**: monotonicity +0.988; top-decile net +16.91 [+8.26, +25.07]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -24.46 | -34.46 |
| 2 | 60000 | -13.18 | -23.18 |
| 3 | 60000 | -6.61 | -16.61 |
| 4 | 60000 | -4.17 | -14.17 |
| 5 | 60000 | -1.20 | -11.20 |
| 6 | 60000 | -2.44 | -12.44 |
| 7 | 60000 | +1.84 | -8.15 |
| 8 | 60000 | +2.66 | -7.34 |
| 9 | 60000 | +7.03 | -2.98 |
| 10 | 60000 | +26.91 | +16.91 |

### Skill by view (rank_ic vs realised forward return)

**bbw_hi**

| value | already_read | early | late |
|---|---|---|---|
| bbw_hi=False | +0.0382 [+0.0076, +0.0712] | +0.0354 [+0.0212, +0.0502] | +0.0601 [+0.0472, +0.0723] |
| bbw_hi=True | +0.0609 [+0.0183, +0.1045] | +0.0738 [+0.0568, +0.0918] | +0.0800 [+0.0625, +0.0979] |

**candidate**

| value | already_read | early | late |
|---|---|---|---|
| candidate=False | +0.0468 [+0.0167, +0.0793] | +0.0509 [+0.0383, +0.0636] | +0.0701 [+0.0579, +0.0819] |
| candidate=True | +0.0976 [+0.0031, +0.1835] | +0.0382 [-0.0089, +0.0841] | +0.0634 [+0.0292, +0.0980] |

**pair**

| value | already_read | early | late |
|---|---|---|---|
| pair=AAVE/USDT | +0.0620 [-0.0001, +0.1309] | +0.0939 [+0.0699, +0.1182] | +0.1019 [+0.0794, +0.1244] |
| pair=AVAX/USDT | +0.0800 [+0.0156, +0.1447] | +0.0181 [-0.0064, +0.0429] | +0.0325 [+0.0106, +0.0541] |
| pair=BCH/USDT | +0.0973 [+0.0420, +0.1490] | +0.0699 [+0.0468, +0.0948] | +0.1149 [+0.0933, +0.1357] |
| pair=DOT/USDT | +0.0542 [-0.0036, +0.1137] | +0.0448 [+0.0225, +0.0670] | +0.0929 [+0.0715, +0.1145] |
| pair=LINK/USDT | +0.0579 [-0.0051, +0.1180] | +0.0269 [+0.0035, +0.0487] | +0.0229 [+0.0028, +0.0445] |
| pair=LTC/USDT | +0.0669 [-0.0051, +0.1381] | +0.0535 [+0.0294, +0.0774] | +0.0562 [+0.0352, +0.0764] |
| pair=NEAR/USDT | +0.0430 [-0.0048, +0.0924] | +0.0474 [+0.0245, +0.0702] | +0.1197 [+0.0957, +0.1444] |
| pair=SOL/USDT | +0.0750 [+0.0147, +0.1387] | +0.0205 [-0.0031, +0.0451] | +0.0168 [-0.0049, +0.0377] |
| pair=XRP/USDT | +0.0254 [-0.0463, +0.1004] | +0.0636 [+0.0379, +0.0890] | +0.0220 [+0.0000, +0.0435] |
| pair=ZEC/USDT | +0.0105 [-0.0460, +0.0712] | +0.1528 [+0.1288, +0.1771] | +0.0780 [+0.0545, +0.1021] |

**short_warmup**

| value | already_read | early | late |
|---|---|---|---|
| short_warmup=False | +0.0531 [+0.0067, +0.1014] | +0.0628 [+0.0463, +0.0783] | +0.0661 [+0.0500, +0.0813] |
| short_warmup=True | +0.0608 [+0.0136, +0.1119] | +0.0500 [+0.0259, +0.0752] | +0.0804 [+0.0584, +0.1023] |

**volreg_on**

| value | already_read | early | late |
|---|---|---|---|
| volreg_on=False | +0.0271 [-0.0185, +0.0734] | +0.0500 [+0.0325, +0.0668] | +0.0715 [+0.0558, +0.0877] |
| volreg_on=True | +0.0784 [+0.0258, +0.1343] | +0.0653 [+0.0459, +0.0867] | +0.0704 [+0.0498, +0.0911] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| tgt_raw16/f02 | +0.041018 | False | +0.016254 | unavailable | unavailable |
| tgt_raw16/f03 | +0.049694 | False | +0.009899 | unavailable | unavailable |
| tgt_raw16/f04 | +0.033125 | False | +0.025759 | unavailable | unavailable |
| tgt_raw16/f05 | +0.036975 | False | +0.017309 | unavailable | unavailable |
| tgt_raw16/f06 | +0.048046 | False | +0.022761 | unavailable | unavailable |
| tgt_raw16/f07 | +0.048156 | False | +0.016680 | unavailable | unavailable |
| tgt_raw16/f08 | +0.054427 | False | +0.012320 | unavailable | unavailable |
| tgt_raw16/f09 | +0.070589 | False | +0.027145 | unavailable | unavailable |
| tgt_raw16/f10 | +0.066224 | False | +0.023085 | unavailable | unavailable |
| tgt_raw16/f11 | +0.056106 | False | +0.015378 | unavailable | unavailable |
| tgt_raw16/f12 | +0.063071 | False | +0.029280 | unavailable | unavailable |
| tgt_raw16/f13 | +0.069013 | False | +0.017116 | unavailable | unavailable |
| tgt_raw16/f14 | +0.064069 | False | +0.015931 | unavailable | unavailable |
| tgt_raw16_f15/f15 | +0.057058 | False | +0.016496 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'already_read': 67200, 'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnpredict@1
- plan sha 25cc9f05ae755eba; commit 4162a431; extra plans ['tgt_raw16_f15']
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

