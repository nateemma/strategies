# Model card: nnnc / NNNC_AT_TRANSFORMER / plan at_transformer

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
- replay agreement: at_transformer/f02 pass (3465 bars, max diff +0.00000000), at_transformer/f04 pass (3850 bars, max diff +0.00000000), at_transformer/f06 pass (3850 bars, max diff +0.00000000), at_transformer/f08 pass (3850 bars, max diff +0.00000000), at_transformer/f11 pass (3850 bars, max diff +0.00000000), at_transformer/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['at_transformer/f02']
- warm-up parity (share of test bars with incomplete causal-input history): at_transformer/f02 0.000, at_transformer/f04 0.000, at_transformer/f06 0.000, at_transformer/f08 0.000, at_transformer/f11 0.000, at_transformer/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4813 [+0.4435, +0.5205] | +0.5027 [+0.4689, +0.5349] |
| persistence | +0.4803 [+0.4445, +0.5151] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5020 [+0.4845, +0.5209] | +0.5042 [+0.4836, +0.5240] |
| tree | +0.5055 [+0.4853, +0.5268] | +0.5101 [+0.4876, +0.5306] |
| null | +0.4946 [+0.4605, +0.5279] | +0.5004 [+0.4673, +0.5336] |
| positive_control | +0.5814 [+0.5734, +0.5897] | +0.5851 [+0.5768, +0.5938] |
| model_minus_persistence | +0.0010 [-0.0464, +0.0499] | +0.0170 [-0.0312, +0.0640] |
| model_minus_linear | -0.0207 [-0.0500, +0.0081] | -0.0015 [-0.0243, +0.0201] |
| model_minus_tree | -0.0242 [-0.0477, +0.0009] | -0.0074 [-0.0269, +0.0118] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5466 [+0.5171, +0.5765] | +0.5488 [+0.5224, +0.5728] |
| persistence | +0.4847 [+0.4605, +0.5093] | +0.4906 [+0.4577, +0.5224] |
| linear | +0.5348 [+0.5207, +0.5501] | +0.5379 [+0.5218, +0.5540] |
| tree | +0.5503 [+0.5350, +0.5666] | +0.5558 [+0.5373, +0.5737] |
| null | +0.5103 [+0.4829, +0.5373] | +0.5168 [+0.4905, +0.5432] |
| positive_control | +0.6885 [+0.6831, +0.6939] | +0.6898 [+0.6845, +0.6956] |
| model_minus_persistence | +0.0619 [+0.0236, +0.1002] | +0.0582 [+0.0166, +0.0978] |
| model_minus_linear | +0.0118 [-0.0121, +0.0357] | +0.0109 [-0.0069, +0.0292] |
| model_minus_tree | -0.0037 [-0.0231, +0.0164] | -0.0070 [-0.0229, +0.0094] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.345; top-decile net +3.06 [-18.43, +22.62]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25774 | +52.98 | +42.98 |
| 2 | 25774 | +13.32 | +3.32 |
| 3 | 25774 | +12.46 | +2.46 |
| 4 | 25774 | -4.83 | -14.83 |
| 5 | 25774 | -7.28 | -17.28 |
| 6 | 25774 | -18.54 | -28.54 |
| 7 | 25774 | -13.63 | -23.64 |
| 8 | 25774 | -3.82 | -13.82 |
| 9 | 25774 | -0.15 | -10.15 |
| 10 | 25774 | +13.06 | +3.06 |

**late**: monotonicity -0.285; top-decile net -17.60 [-52.58, +13.99]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | +30.00 | +20.00 |
| 2 | 25440 | +1.60 | -8.40 |
| 3 | 25440 | -9.91 | -19.91 |
| 4 | 25440 | -21.50 | -31.50 |
| 5 | 25440 | -16.81 | -26.81 |
| 6 | 25440 | -12.47 | -22.47 |
| 7 | 25440 | -12.83 | -22.83 |
| 8 | 25440 | -6.85 | -16.85 |
| 9 | 25440 | -13.28 | -23.28 |
| 10 | 25440 | -7.60 | -17.60 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5018 [+0.4701, +0.5321] | +0.5074 [+0.4797, +0.5353] |
| bbw_hi=True | +0.4715 [+0.4262, +0.5176] | +0.4982 [+0.4609, +0.5345] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4813 [+0.4435, +0.5205] | +0.5027 [+0.4689, +0.5349] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4836 [+0.4355, +0.5372] | +0.5196 [+0.4709, +0.5655] |
| pair=AVAX/USDT | +0.4645 [+0.4143, +0.5135] | +0.5001 [+0.4539, +0.5467] |
| pair=BCH/USDT | +0.4885 [+0.4372, +0.5443] | +0.5146 [+0.4712, +0.5588] |
| pair=DOT/USDT | +0.4748 [+0.4219, +0.5254] | +0.4956 [+0.4472, +0.5418] |
| pair=LINK/USDT | +0.4792 [+0.4326, +0.5299] | +0.5187 [+0.4687, +0.5680] |
| pair=LTC/USDT | +0.4881 [+0.4378, +0.5389] | +0.5158 [+0.4595, +0.5721] |
| pair=NEAR/USDT | +0.4893 [+0.4330, +0.5473] | +0.5016 [+0.4521, +0.5507] |
| pair=SOL/USDT | +0.4703 [+0.4184, +0.5225] | +0.4957 [+0.4486, +0.5426] |
| pair=XRP/USDT | +0.4878 [+0.4350, +0.5393] | +0.4934 [+0.4433, +0.5419] |
| pair=ZEC/USDT | +0.4833 [+0.4325, +0.5367] | +0.4881 [+0.4290, +0.5470] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4813 [+0.4435, +0.5205] | +0.5027 [+0.4689, +0.5349] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5063 [+0.4705, +0.5409] | +0.5136 [+0.4804, +0.5456] |
| volreg_on=True | +0.4526 [+0.3939, +0.5110] | +0.4919 [+0.4420, +0.5421] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| at_transformer/f02 | +0.049029 | False | -0.016005 | unavailable | unavailable |
| at_transformer/f04 | +0.051759 | False | -0.043117 | unavailable | unavailable |
| at_transformer/f06 | +0.048431 | False | -0.029259 | unavailable | unavailable |
| at_transformer/f08 | +0.051076 | False | -0.029037 | unavailable | unavailable |
| at_transformer/f11 | +0.051885 | False | -0.016398 | unavailable | unavailable |
| at_transformer/f14 | +0.040053 | False | -0.022077 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 257740, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha ccdb5e5ca308069f; commit 63e1cf09; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

