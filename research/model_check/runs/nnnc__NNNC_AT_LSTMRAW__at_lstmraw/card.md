# Model card: nnnc / NNNC_AT_LSTMRAW / plan at_lstmraw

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
- replay agreement: at_lstmraw/f02 pass (3465 bars, max diff +0.00000000), at_lstmraw/f04 pass (3850 bars, max diff +0.00000000), at_lstmraw/f06 pass (3850 bars, max diff +0.00000000), at_lstmraw/f08 pass (3850 bars, max diff +0.00000000), at_lstmraw/f11 pass (3850 bars, max diff +0.00000000), at_lstmraw/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['at_lstmraw/f02']
- warm-up parity (share of test bars with incomplete causal-input history): at_lstmraw/f02 0.000, at_lstmraw/f04 0.000, at_lstmraw/f06 0.000, at_lstmraw/f08 0.000, at_lstmraw/f11 0.000, at_lstmraw/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4812 [+0.4465, +0.5187] | +0.5020 [+0.4689, +0.5329] |
| persistence | +0.4803 [+0.4445, +0.5151] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5020 [+0.4845, +0.5209] | +0.5042 [+0.4836, +0.5240] |
| tree | +0.5055 [+0.4853, +0.5268] | +0.5101 [+0.4876, +0.5306] |
| null | +0.4995 [+0.4670, +0.5301] | +0.5006 [+0.4681, +0.5345] |
| positive_control | +0.5814 [+0.5734, +0.5897] | +0.5851 [+0.5768, +0.5938] |
| model_minus_persistence | +0.0008 [-0.0454, +0.0478] | +0.0163 [-0.0310, +0.0630] |
| model_minus_linear | -0.0209 [-0.0476, +0.0059] | -0.0022 [-0.0244, +0.0185] |
| model_minus_tree | -0.0243 [-0.0447, -0.0024] | -0.0080 [-0.0259, +0.0095] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5454 [+0.5177, +0.5739] | +0.5540 [+0.5281, +0.5777] |
| persistence | +0.4847 [+0.4605, +0.5093] | +0.4906 [+0.4577, +0.5224] |
| linear | +0.5348 [+0.5207, +0.5501] | +0.5379 [+0.5218, +0.5540] |
| tree | +0.5503 [+0.5350, +0.5666] | +0.5558 [+0.5373, +0.5737] |
| null | +0.5116 [+0.4865, +0.5358] | +0.5167 [+0.4915, +0.5429] |
| positive_control | +0.6885 [+0.6831, +0.6939] | +0.6898 [+0.6845, +0.6956] |
| model_minus_persistence | +0.0607 [+0.0242, +0.0972] | +0.0634 [+0.0232, +0.1030] |
| model_minus_linear | +0.0106 [-0.0110, +0.0321] | +0.0161 [-0.0014, +0.0334] |
| model_minus_tree | -0.0050 [-0.0217, +0.0120] | -0.0019 [-0.0163, +0.0126] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.406; top-decile net -4.42 [-27.48, +16.37]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25774 | +66.79 | +56.79 |
| 2 | 25774 | +9.67 | -0.33 |
| 3 | 25774 | +6.29 | -3.71 |
| 4 | 25774 | -4.14 | -14.14 |
| 5 | 25774 | -13.03 | -23.03 |
| 6 | 25774 | -13.81 | -23.81 |
| 7 | 25774 | -8.30 | -18.30 |
| 8 | 25774 | -3.55 | -13.55 |
| 9 | 25774 | -1.93 | -11.93 |
| 10 | 25774 | +5.58 | -4.42 |

**late**: monotonicity -0.297; top-decile net -12.59 [-42.98, +15.59]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | +30.66 | +20.66 |
| 2 | 25440 | -2.63 | -12.63 |
| 3 | 25440 | -10.87 | -20.87 |
| 4 | 25440 | -8.83 | -18.83 |
| 5 | 25440 | -15.95 | -25.95 |
| 6 | 25440 | -15.40 | -25.40 |
| 7 | 25440 | -18.19 | -28.19 |
| 8 | 25440 | -15.52 | -25.52 |
| 9 | 25440 | -10.35 | -20.35 |
| 10 | 25440 | -2.59 | -12.59 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5082 [+0.4807, +0.5328] | +0.5129 [+0.4869, +0.5391] |
| bbw_hi=True | +0.4670 [+0.4203, +0.5139] | +0.4930 [+0.4552, +0.5286] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4812 [+0.4465, +0.5187] | +0.5020 [+0.4689, +0.5329] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4773 [+0.4248, +0.5292] | +0.5246 [+0.4742, +0.5725] |
| pair=AVAX/USDT | +0.4736 [+0.4243, +0.5226] | +0.4953 [+0.4515, +0.5398] |
| pair=BCH/USDT | +0.4815 [+0.4328, +0.5321] | +0.5166 [+0.4748, +0.5580] |
| pair=DOT/USDT | +0.4770 [+0.4286, +0.5242] | +0.5019 [+0.4530, +0.5440] |
| pair=LINK/USDT | +0.4706 [+0.4248, +0.5192] | +0.5101 [+0.4624, +0.5555] |
| pair=LTC/USDT | +0.4921 [+0.4460, +0.5398] | +0.5098 [+0.4566, +0.5619] |
| pair=NEAR/USDT | +0.4874 [+0.4353, +0.5393] | +0.5078 [+0.4597, +0.5542] |
| pair=SOL/USDT | +0.4689 [+0.4172, +0.5199] | +0.4891 [+0.4426, +0.5340] |
| pair=XRP/USDT | +0.4852 [+0.4376, +0.5337] | +0.4924 [+0.4428, +0.5385] |
| pair=ZEC/USDT | +0.4916 [+0.4418, +0.5444] | +0.4886 [+0.4324, +0.5430] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4812 [+0.4465, +0.5187] | +0.5020 [+0.4689, +0.5329] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5057 [+0.4709, +0.5394] | +0.5178 [+0.4872, +0.5471] |
| volreg_on=True | +0.4522 [+0.3943, +0.5116] | +0.4861 [+0.4364, +0.5360] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| at_lstmraw/f02 | +0.033677 | False | -0.041077 | unavailable | unavailable |
| at_lstmraw/f04 | +0.048198 | False | -0.055294 | unavailable | unavailable |
| at_lstmraw/f06 | +0.040535 | False | -0.031441 | unavailable | unavailable |
| at_lstmraw/f08 | +0.050138 | False | -0.042609 | unavailable | unavailable |
| at_lstmraw/f11 | +0.049636 | False | -0.013845 | unavailable | unavailable |
| at_lstmraw/f14 | +0.040421 | False | -0.020691 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 257740, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha b67be64d4ca3380c; commit 63e1cf09; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

