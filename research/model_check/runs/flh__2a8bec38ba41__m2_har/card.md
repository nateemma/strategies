# Model card: flh / 2a8bec38ba41 / plan m2_har

## Verdict (buy): **MODEL_FAIL**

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
- replay agreement: m2_har/f02 pass (2880 bars, max diff +0.00000000), m2_har/f04 pass (2880 bars, max diff +0.00000000), m2_har/f06 pass (2880 bars, max diff +0.00000000), m2_har/f08 pass (2880 bars, max diff +0.00000000), m2_har/f11 pass (2880 bars, max diff +0.00000000), m2_har/f14 pass (2880 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): none
- warm-up parity (share of test bars with incomplete causal-input history): m2_har/f02 0.000, m2_har/f04 0.000, m2_har/f06 0.000, m2_har/f08 0.000, m2_har/f11 0.000, m2_har/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4832 [+0.4450, +0.5221] | +0.5046 [+0.4730, +0.5340] |
| persistence | +0.4804 [+0.4449, +0.5150] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5000 [+0.4742, +0.5267] | +0.5041 [+0.4775, +0.5277] |
| tree | +0.5008 [+0.4706, +0.5319] | +0.5016 [+0.4709, +0.5296] |
| null | +0.4914 [+0.4560, +0.5268] | +0.4975 [+0.4689, +0.5285] |
| positive_control | +0.5832 [+0.5755, +0.5914] | +0.5851 [+0.5768, +0.5938] |
| model_minus_persistence | +0.0028 [-0.0462, +0.0505] | +0.0189 [-0.0258, +0.0613] |
| model_minus_linear | -0.0168 [-0.0416, +0.0087] | +0.0005 [-0.0197, +0.0203] |
| model_minus_tree | -0.0176 [-0.0387, +0.0026] | +0.0030 [-0.0094, +0.0158] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5514 [+0.5218, +0.5813] | +0.5573 [+0.5323, +0.5797] |
| persistence | +0.4846 [+0.4604, +0.5092] | +0.4906 [+0.4577, +0.5224] |
| linear | +0.5395 [+0.5187, +0.5602] | +0.5380 [+0.5164, +0.5569] |
| tree | +0.5549 [+0.5324, +0.5781] | +0.5481 [+0.5239, +0.5717] |
| null | +0.5181 [+0.4886, +0.5464] | +0.5161 [+0.4926, +0.5400] |
| positive_control | +0.6893 [+0.6839, +0.6949] | +0.6898 [+0.6845, +0.6956] |
| model_minus_persistence | +0.0668 [+0.0268, +0.1040] | +0.0668 [+0.0269, +0.1043] |
| model_minus_linear | +0.0119 [-0.0077, +0.0317] | +0.0193 [+0.0024, +0.0366] |
| model_minus_tree | -0.0035 [-0.0202, +0.0133] | +0.0092 [-0.0013, +0.0200] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.539; top-decile net -7.24 [-32.17, +16.93]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25920 | +48.01 | +38.01 |
| 2 | 25920 | +22.71 | +12.71 |
| 3 | 25920 | -0.75 | -10.75 |
| 4 | 25920 | -0.06 | -10.06 |
| 5 | 25920 | +0.29 | -9.71 |
| 6 | 25920 | +1.80 | -8.20 |
| 7 | 25920 | -1.46 | -11.46 |
| 8 | 25921 | -5.35 | -15.35 |
| 9 | 25919 | -8.61 | -18.61 |
| 10 | 25920 | +2.76 | -7.24 |

**late**: monotonicity -0.042; top-decile net -4.49 [-29.96, +19.73]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | +14.42 | +4.42 |
| 2 | 25440 | -0.10 | -10.10 |
| 3 | 25440 | -11.32 | -21.32 |
| 4 | 25440 | -14.09 | -24.09 |
| 5 | 25440 | -19.80 | -29.80 |
| 6 | 25440 | -17.46 | -27.46 |
| 7 | 25440 | -13.69 | -23.69 |
| 8 | 25440 | -6.78 | -16.78 |
| 9 | 25440 | -6.33 | -16.33 |
| 10 | 25440 | +5.51 | -4.49 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5021 [+0.4687, +0.5324] | +0.5120 [+0.4865, +0.5377] |
| bbw_hi=True | +0.4755 [+0.4277, +0.5249] | +0.4993 [+0.4632, +0.5346] |

- candidate: unavailable
**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4960 [+0.4473, +0.5470] | +0.5179 [+0.4683, +0.5634] |
| pair=AVAX/USDT | +0.4690 [+0.4074, +0.5288] | +0.4862 [+0.4353, +0.5357] |
| pair=BCH/USDT | +0.4998 [+0.4480, +0.5520] | +0.4979 [+0.4550, +0.5362] |
| pair=DOT/USDT | +0.4552 [+0.3927, +0.5162] | +0.5119 [+0.4658, +0.5558] |
| pair=LINK/USDT | +0.4769 [+0.4294, +0.5249] | +0.5141 [+0.4596, +0.5674] |
| pair=LTC/USDT | +0.4832 [+0.4317, +0.5366] | +0.5349 [+0.4769, +0.5932] |
| pair=NEAR/USDT | +0.4837 [+0.4283, +0.5377] | +0.5191 [+0.4746, +0.5609] |
| pair=SOL/USDT | +0.4729 [+0.4185, +0.5291] | +0.4914 [+0.4373, +0.5464] |
| pair=XRP/USDT | +0.5144 [+0.4568, +0.5695] | +0.4874 [+0.4336, +0.5405] |
| pair=ZEC/USDT | +0.4941 [+0.4429, +0.5463] | +0.4992 [+0.4377, +0.5582] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4832 [+0.4450, +0.5221] | +0.5046 [+0.4730, +0.5340] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4970 [+0.4628, +0.5320] | +0.5181 [+0.4906, +0.5445] |
| volreg_on=True | +0.4675 [+0.4032, +0.5324] | +0.4916 [+0.4443, +0.5365] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| m2_har/f02 | +0.032265 | False | -0.045213 | -0.07981091 | 7 |
| m2_har/f04 | +0.044317 | False | -0.038438 | -0.05458138 | 1 |
| m2_har/f06 | +0.044680 | False | -0.033109 | 0.04036175 | 16 |
| m2_har/f08 | +0.044211 | False | -0.017050 | -0.01531287 | 10 |
| m2_har/f11 | +0.054195 | False | -0.009705 | -0.00440809 | 25 |
| m2_har/f14 | +0.040363 | False | -0.009532 | 0.00843028 | 30 |

## Provenance

- judged eras: early, late; bars per era: {'early': 259200, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter flh@1
- plan sha fddb4dec2935c223; commit 9dcd5ade; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

