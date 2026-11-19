# Model card: nnnc / NNNC_AT_WAVENET / plan at_wavenet

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | no |
| early_ci_above_chance | no |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: at_wavenet/f02 pass (3465 bars, max diff +0.00000000), at_wavenet/f04 pass (3850 bars, max diff +0.00000000), at_wavenet/f06 pass (3850 bars, max diff +0.00000000), at_wavenet/f08 pass (3850 bars, max diff +0.00000000), at_wavenet/f11 pass (3850 bars, max diff +0.00000000), at_wavenet/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['at_wavenet/f02']
- warm-up parity (share of test bars with incomplete causal-input history): at_wavenet/f02 0.000, at_wavenet/f04 0.000, at_wavenet/f06 0.000, at_wavenet/f08 0.000, at_wavenet/f11 0.000, at_wavenet/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4764 [+0.4339, +0.5231] | +0.4992 [+0.4597, +0.5371] |
| persistence | +0.4803 [+0.4445, +0.5151] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5020 [+0.4845, +0.5209] | +0.5042 [+0.4836, +0.5240] |
| tree | +0.5055 [+0.4853, +0.5268] | +0.5101 [+0.4876, +0.5306] |
| null | +0.4874 [+0.4476, +0.5260] | +0.5008 [+0.4604, +0.5423] |
| positive_control | +0.5814 [+0.5734, +0.5897] | +0.5851 [+0.5768, +0.5938] |
| model_minus_persistence | -0.0039 [-0.0559, +0.0508] | +0.0135 [-0.0372, +0.0656] |
| model_minus_linear | -0.0256 [-0.0604, +0.0100] | -0.0050 [-0.0330, +0.0232] |
| model_minus_tree | -0.0290 [-0.0593, +0.0020] | -0.0109 [-0.0361, +0.0149] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5379 [+0.5038, +0.5733] | +0.5432 [+0.5124, +0.5721] |
| persistence | +0.4847 [+0.4605, +0.5093] | +0.4906 [+0.4577, +0.5224] |
| linear | +0.5348 [+0.5207, +0.5501] | +0.5379 [+0.5218, +0.5540] |
| tree | +0.5503 [+0.5350, +0.5666] | +0.5558 [+0.5373, +0.5737] |
| null | +0.5061 [+0.4753, +0.5365] | +0.5183 [+0.4870, +0.5501] |
| positive_control | +0.6885 [+0.6831, +0.6939] | +0.6898 [+0.6845, +0.6956] |
| model_minus_persistence | +0.0532 [+0.0116, +0.0976] | +0.0527 [+0.0100, +0.0961] |
| model_minus_linear | +0.0031 [-0.0252, +0.0312] | +0.0054 [-0.0168, +0.0278] |
| model_minus_tree | -0.0124 [-0.0378, +0.0130] | -0.0126 [-0.0336, +0.0091] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.358; top-decile net -0.12 [-19.31, +17.96]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25774 | +52.24 | +42.24 |
| 2 | 25774 | +21.11 | +11.11 |
| 3 | 25774 | +7.09 | -2.91 |
| 4 | 25774 | -6.79 | -16.79 |
| 5 | 25774 | -11.62 | -21.62 |
| 6 | 25774 | -10.46 | -20.46 |
| 7 | 25774 | -9.61 | -19.61 |
| 8 | 25774 | -8.97 | -18.97 |
| 9 | 25774 | +0.71 | -9.29 |
| 10 | 25774 | +9.88 | -0.12 |

**late**: monotonicity -0.200; top-decile net -15.23 [-44.32, +12.75]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | +44.27 | +34.27 |
| 2 | 25440 | +4.32 | -5.68 |
| 3 | 25440 | -11.68 | -21.68 |
| 4 | 25440 | -24.91 | -34.91 |
| 5 | 25440 | -17.31 | -27.31 |
| 6 | 25440 | -17.13 | -27.13 |
| 7 | 25440 | -18.57 | -28.57 |
| 8 | 25440 | -12.11 | -22.11 |
| 9 | 25440 | -11.32 | -21.32 |
| 10 | 25440 | -5.24 | -15.23 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4975 [+0.4583, +0.5388] | +0.5069 [+0.4736, +0.5417] |
| bbw_hi=True | +0.4673 [+0.4164, +0.5196] | +0.4917 [+0.4489, +0.5326] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4764 [+0.4339, +0.5231] | +0.4992 [+0.4597, +0.5371] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4754 [+0.4179, +0.5348] | +0.5242 [+0.4656, +0.5793] |
| pair=AVAX/USDT | +0.4679 [+0.4126, +0.5268] | +0.4924 [+0.4419, +0.5420] |
| pair=BCH/USDT | +0.4872 [+0.4290, +0.5506] | +0.4973 [+0.4487, +0.5474] |
| pair=DOT/USDT | +0.4624 [+0.4027, +0.5263] | +0.4955 [+0.4415, +0.5477] |
| pair=LINK/USDT | +0.4736 [+0.4220, +0.5277] | +0.5199 [+0.4645, +0.5741] |
| pair=LTC/USDT | +0.4799 [+0.4247, +0.5404] | +0.5105 [+0.4483, +0.5729] |
| pair=NEAR/USDT | +0.4821 [+0.4194, +0.5442] | +0.5114 [+0.4537, +0.5663] |
| pair=SOL/USDT | +0.4658 [+0.4096, +0.5262] | +0.4878 [+0.4338, +0.5397] |
| pair=XRP/USDT | +0.4776 [+0.4174, +0.5354] | +0.4858 [+0.4311, +0.5385] |
| pair=ZEC/USDT | +0.4819 [+0.4299, +0.5364] | +0.4802 [+0.4190, +0.5419] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4764 [+0.4339, +0.5231] | +0.4992 [+0.4597, +0.5371] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4973 [+0.4549, +0.5408] | +0.5152 [+0.4748, +0.5544] |
| volreg_on=True | +0.4519 [+0.3852, +0.5190] | +0.4813 [+0.4248, +0.5388] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| at_wavenet/f02 | +0.036292 | False | -0.032523 | unavailable | unavailable |
| at_wavenet/f04 | +0.049044 | False | -0.045718 | unavailable | unavailable |
| at_wavenet/f06 | +0.040995 | False | -0.036596 | unavailable | unavailable |
| at_wavenet/f08 | +0.044369 | False | -0.046623 | unavailable | unavailable |
| at_wavenet/f11 | +0.046142 | False | -0.030830 | unavailable | unavailable |
| at_wavenet/f14 | +0.038578 | False | -0.032041 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 257740, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 0e91349ca1246a31; commit 63e1cf09; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

