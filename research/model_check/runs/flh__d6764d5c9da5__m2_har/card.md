# Model card: flh / d6764d5c9da5 / plan m2_har

## Verdict (buy): **MODEL_FAIL**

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
- replay agreement: m2_har/f02 pass (2880 bars, max diff +0.00000000), m2_har/f04 pass (2880 bars, max diff +0.00000000), m2_har/f06 pass (2880 bars, max diff +0.00000000), m2_har/f08 pass (2880 bars, max diff +0.00000000), m2_har/f11 pass (2880 bars, max diff +0.00000000), m2_har/f14 pass (2880 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): none
- warm-up parity (share of test bars with incomplete causal-input history): m2_har/f02 0.000, m2_har/f04 0.000, m2_har/f06 0.000, m2_har/f08 0.000, m2_har/f11 0.000, m2_har/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5179 [+0.4758, +0.5582] | +0.4950 [+0.4501, +0.5405] |
| persistence | +0.4804 [+0.4449, +0.5150] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5147 [+0.4723, +0.5560] | +0.4978 [+0.4533, +0.5409] |
| tree | +0.5166 [+0.4709, +0.5588] | +0.4929 [+0.4462, +0.5392] |
| null | +0.5207 [+0.4830, +0.5586] | +0.4884 [+0.4418, +0.5349] |
| positive_control | +0.5859 [+0.5748, +0.5969] | +0.5931 [+0.5811, +0.6055] |
| model_minus_persistence | +0.0376 [-0.0101, +0.0827] | +0.0093 [-0.0476, +0.0657] |
| model_minus_linear | +0.0032 [-0.0112, +0.0177] | -0.0028 [-0.0226, +0.0157] |
| model_minus_tree | +0.0013 [-0.0111, +0.0140] | +0.0021 [-0.0131, +0.0164] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6233 [+0.5975, +0.6472] | +0.5788 [+0.5478, +0.6095] |
| persistence | +0.5225 [+0.4943, +0.5491] | +0.5315 [+0.4980, +0.5657] |
| linear | +0.5965 [+0.5678, +0.6219] | +0.5623 [+0.5310, +0.5915] |
| tree | +0.6127 [+0.5830, +0.6390] | +0.5733 [+0.5410, +0.6035] |
| null | +0.5583 [+0.5306, +0.5860] | +0.5120 [+0.4763, +0.5469] |
| positive_control | +0.7135 [+0.7079, +0.7193] | +0.7055 [+0.6998, +0.7116] |
| model_minus_persistence | +0.1008 [+0.0706, +0.1319] | +0.0474 [+0.0078, +0.0864] |
| model_minus_linear | +0.0268 [+0.0152, +0.0383] | +0.0165 [+0.0002, +0.0318] |
| model_minus_tree | +0.0107 [-0.0001, +0.0220] | +0.0056 [-0.0067, +0.0175] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.309; top-decile net +11.57 [-15.63, +39.29]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25920 | +9.51 | -0.49 |
| 2 | 25920 | -9.01 | -19.01 |
| 3 | 25920 | -2.47 | -12.47 |
| 4 | 25920 | +8.35 | -1.65 |
| 5 | 25920 | +11.08 | +1.08 |
| 6 | 25920 | +1.30 | -8.70 |
| 7 | 25920 | +5.00 | -5.00 |
| 8 | 25920 | +7.74 | -2.26 |
| 9 | 25920 | +6.28 | -3.72 |
| 10 | 25920 | +21.57 | +11.57 |

**late**: monotonicity +0.588; top-decile net -16.55 [-58.36, +25.10]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | -20.71 | -30.71 |
| 2 | 25440 | -4.76 | -14.76 |
| 3 | 25440 | -10.17 | -20.17 |
| 4 | 25440 | -8.02 | -18.02 |
| 5 | 25440 | -11.30 | -21.30 |
| 6 | 25440 | -7.59 | -17.59 |
| 7 | 25440 | -1.71 | -11.71 |
| 8 | 25440 | -5.24 | -15.24 |
| 9 | 25440 | +6.39 | -3.61 |
| 10 | 25440 | -6.54 | -16.55 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5223 [+0.4765, +0.5663] | +0.4896 [+0.4345, +0.5434] |
| bbw_hi=True | +0.5034 [+0.4594, +0.5439] | +0.4969 [+0.4494, +0.5413] |

- candidate: unavailable
**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5383 [+0.4728, +0.6027] | +0.5064 [+0.4544, +0.5570] |
| pair=AVAX/USDT | +0.5258 [+0.4575, +0.5867] | +0.4861 [+0.4192, +0.5521] |
| pair=BCH/USDT | +0.5016 [+0.4338, +0.5667] | +0.4890 [+0.4225, +0.5509] |
| pair=DOT/USDT | +0.5238 [+0.4497, +0.5922] | +0.4978 [+0.4405, +0.5540] |
| pair=LINK/USDT | +0.5080 [+0.4425, +0.5712] | +0.4579 [+0.3915, +0.5214] |
| pair=LTC/USDT | +0.5132 [+0.4393, +0.5838] | +0.4844 [+0.4091, +0.5565] |
| pair=NEAR/USDT | +0.5027 [+0.4419, +0.5591] | +0.5031 [+0.4500, +0.5539] |
| pair=SOL/USDT | +0.5245 [+0.4535, +0.5864] | +0.5015 [+0.4295, +0.5716] |
| pair=XRP/USDT | +0.5627 [+0.4975, +0.6270] | +0.5212 [+0.4528, +0.5924] |
| pair=ZEC/USDT | +0.4959 [+0.4503, +0.5433] | +0.5009 [+0.4418, +0.5605] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5179 [+0.4758, +0.5582] | +0.4950 [+0.4501, +0.5405] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5128 [+0.4678, +0.5573] | +0.4900 [+0.4331, +0.5496] |
| volreg_on=True | +0.5179 [+0.4650, +0.5653] | +0.4929 [+0.4342, +0.5519] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| m2_har/f02 | +0.090569 | False | -0.003732 | -0.24704947 | 35 |
| m2_har/f04 | +0.067183 | False | +0.001838 | -0.01107926 | 9 |
| m2_har/f06 | +0.073822 | False | +0.018593 | 0.19271481 | 40 |
| m2_har/f08 | +0.048242 | False | +0.020232 | 0.11872269 | 2 |
| m2_har/f11 | +0.062197 | False | -0.017213 | 0.30926654 | 14 |
| m2_har/f14 | +0.086200 | False | +0.020197 | 0.05564213 | 22 |

## Provenance

- judged eras: early, late; bars per era: {'early': 259200, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter flh@1
- plan sha f7caa3f3c538cde4; commit 9dcd5ade; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

