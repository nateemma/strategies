# Model card: nnnc / NNNC_GbbFwdMae_Open / plan 20261008-051210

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
- replay agreement: 20261008-051210/f02 pass (3465 bars, max diff +0.00000000), 20261008-051210/f03 pass (3850 bars, max diff +0.00000000), 20261008-051210/f04 pass (3850 bars, max diff +0.00000000), 20261008-051210/f05 pass (3850 bars, max diff +0.00000000), 20261008-051210/f06 pass (3850 bars, max diff +0.00000000), 20261008-051210/f07 pass (3850 bars, max diff +0.00000000), 20261008-051210/f08 pass (3850 bars, max diff +0.00000000), 20261008-051210/f09 pass (3850 bars, max diff +0.00000000), 20261008-051210/f10 pass (3850 bars, max diff +0.00000000), 20261008-051210/f11 pass (3850 bars, max diff +0.00000000), 20261008-051210/f12 pass (3850 bars, max diff +0.00000000), 20261008-051210/f13 pass (3850 bars, max diff +0.00000000), 20261008-051210/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['20261008-051210/f02']
- warm-up parity (share of test bars with incomplete causal-input history): 20261008-051210/f02 0.000, 20261008-051210/f03 0.000, 20261008-051210/f04 0.000, 20261008-051210/f05 0.000, 20261008-051210/f06 0.000, 20261008-051210/f07 0.000, 20261008-051210/f08 0.000, 20261008-051210/f09 0.000, 20261008-051210/f10 0.000, 20261008-051210/f11 0.000, 20261008-051210/f12 0.000, 20261008-051210/f13 0.000, 20261008-051210/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5178 [+0.4880, +0.5481] | +0.5073 [+0.4773, +0.5378] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5265 [+0.5082, +0.5450] | +0.5169 [+0.4976, +0.5349] |
| tree | +0.5079 [+0.4795, +0.5381] | +0.5063 [+0.4777, +0.5333] |
| null | +0.5021 [+0.4751, +0.5282] | +0.5010 [+0.4730, +0.5289] |
| positive_control | +0.5333 [+0.5268, +0.5401] | +0.5338 [+0.5278, +0.5395] |
| model_minus_persistence | +0.0321 [-0.0141, +0.0761] | +0.0260 [-0.0208, +0.0737] |
| model_minus_linear | -0.0087 [-0.0301, +0.0129] | -0.0096 [-0.0335, +0.0158] |
| model_minus_tree | +0.0099 [-0.0135, +0.0325] | +0.0010 [-0.0273, +0.0321] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9512 [+0.9464, +0.9560] | +0.9466 [+0.9429, +0.9501] |
| persistence | +0.3492 [+0.3255, +0.3742] | +0.3057 [+0.2859, +0.3257] |
| linear | +0.8994 [+0.8940, +0.9049] | +0.9048 [+0.8999, +0.9097] |
| tree | +0.9534 [+0.9501, +0.9568] | +0.9481 [+0.9453, +0.9510] |
| null | +0.5492 [+0.5308, +0.5683] | +0.5546 [+0.5333, +0.5750] |
| positive_control | +0.8272 [+0.8240, +0.8303] | +0.8281 [+0.8251, +0.8311] |
| model_minus_persistence | +0.6020 [+0.5776, +0.6255] | +0.6409 [+0.6206, +0.6607] |
| model_minus_linear | +0.0518 [+0.0453, +0.0584] | +0.0418 [+0.0362, +0.0473] |
| model_minus_tree | -0.0022 [-0.0052, +0.0007] | -0.0016 [-0.0038, +0.0006] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.976; top-decile net +34.67 [+8.15, +61.33]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -4.52 | -14.52 |
| 2 | 51695 | -3.90 | -13.90 |
| 3 | 51693 | -2.71 | -12.71 |
| 4 | 51694 | -0.62 | -10.62 |
| 5 | 51694 | +4.94 | -5.06 |
| 6 | 51694 | +3.79 | -6.21 |
| 7 | 51694 | +9.41 | -0.59 |
| 8 | 51694 | +7.60 | -2.40 |
| 9 | 51694 | +39.71 | +29.71 |
| 10 | 51694 | +44.67 | +34.67 |

**late**: monotonicity +0.564; top-decile net +8.91 [-18.96, +36.70]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -7.69 | -17.69 |
| 2 | 60000 | -6.53 | -16.53 |
| 3 | 60000 | -7.97 | -17.97 |
| 4 | 60000 | -9.43 | -19.43 |
| 5 | 60000 | -9.69 | -19.69 |
| 6 | 60000 | -8.64 | -18.64 |
| 7 | 60000 | -7.35 | -17.35 |
| 8 | 60000 | -3.29 | -13.29 |
| 9 | 60000 | -0.27 | -10.27 |
| 10 | 60000 | +18.91 | +8.91 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4974 [+0.4574, +0.5328] | +0.5027 [+0.4579, +0.5482] |
| bbw_hi=True | +0.5241 [+0.4934, +0.5533] | +0.5162 [+0.4888, +0.5409] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5173 [+0.4879, +0.5468] | +0.5066 [+0.4769, +0.5372] |
| candidate=True | +0.4937 [+0.4202, +0.5653] | +0.5184 [+0.4397, +0.5957] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5220 [+0.4856, +0.5574] | +0.5088 [+0.4749, +0.5415] |
| pair=AVAX/USDT | +0.5167 [+0.4780, +0.5533] | +0.5016 [+0.4634, +0.5380] |
| pair=BCH/USDT | +0.5195 [+0.4809, +0.5588] | +0.5115 [+0.4763, +0.5461] |
| pair=DOT/USDT | +0.5160 [+0.4747, +0.5573] | +0.4990 [+0.4649, +0.5337] |
| pair=LINK/USDT | +0.5126 [+0.4749, +0.5501] | +0.5034 [+0.4647, +0.5412] |
| pair=LTC/USDT | +0.5015 [+0.4585, +0.5432] | +0.5103 [+0.4722, +0.5501] |
| pair=NEAR/USDT | +0.5271 [+0.4902, +0.5640] | +0.5161 [+0.4829, +0.5485] |
| pair=SOL/USDT | +0.5298 [+0.4907, +0.5680] | +0.4990 [+0.4578, +0.5398] |
| pair=XRP/USDT | +0.5159 [+0.4731, +0.5601] | +0.5004 [+0.4606, +0.5408] |
| pair=ZEC/USDT | +0.5369 [+0.5059, +0.5682] | +0.5277 [+0.4970, +0.5597] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5178 [+0.4880, +0.5481] | +0.5073 [+0.4773, +0.5378] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4993 [+0.4650, +0.5316] | +0.5010 [+0.4623, +0.5389] |
| volreg_on=True | +0.5313 [+0.4940, +0.5703] | +0.5181 [+0.4820, +0.5552] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 20261008-051210/f02 | +0.196281 | False | +0.006411 | unavailable | unavailable |
| 20261008-051210/f03 | +0.247956 | False | +0.005459 | unavailable | unavailable |
| 20261008-051210/f04 | +0.284449 | False | +0.006812 | unavailable | unavailable |
| 20261008-051210/f05 | +0.261759 | False | +0.006429 | unavailable | unavailable |
| 20261008-051210/f06 | +0.270483 | False | +0.007140 | unavailable | unavailable |
| 20261008-051210/f07 | +0.305022 | False | +0.007088 | unavailable | unavailable |
| 20261008-051210/f08 | +0.318111 | False | +0.001166 | unavailable | unavailable |
| 20261008-051210/f09 | +0.268747 | False | +0.004234 | unavailable | unavailable |
| 20261008-051210/f10 | +0.254460 | False | +0.001007 | unavailable | unavailable |
| 20261008-051210/f11 | +0.300371 | False | +0.004192 | unavailable | unavailable |
| 20261008-051210/f12 | +0.284706 | False | +0.004562 | unavailable | unavailable |
| 20261008-051210/f13 | +0.245822 | False | -0.001086 | unavailable | unavailable |
| 20261008-051210/f14 | +0.212229 | False | +0.005476 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 77321dff421466a3; commit 12a1e716; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

