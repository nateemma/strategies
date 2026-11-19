# Model card: nnnc / NNNC_AT_MLP / plan at_mlp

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
- replay agreement: at_mlp/f02 pass (3465 bars, max diff +0.00000000), at_mlp/f04 pass (3850 bars, max diff +0.00000000), at_mlp/f06 pass (3850 bars, max diff +0.00000000), at_mlp/f08 pass (3850 bars, max diff +0.00000000), at_mlp/f11 pass (3850 bars, max diff +0.00000000), at_mlp/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['at_mlp/f02']
- warm-up parity (share of test bars with incomplete causal-input history): at_mlp/f02 0.000, at_mlp/f04 0.000, at_mlp/f06 0.000, at_mlp/f08 0.000, at_mlp/f11 0.000, at_mlp/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4803 [+0.4470, +0.5164] | +0.5024 [+0.4686, +0.5333] |
| persistence | +0.4803 [+0.4445, +0.5151] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5020 [+0.4845, +0.5209] | +0.5042 [+0.4836, +0.5240] |
| tree | +0.5055 [+0.4853, +0.5268] | +0.5101 [+0.4876, +0.5306] |
| null | +0.4973 [+0.4669, +0.5264] | +0.5030 [+0.4700, +0.5365] |
| positive_control | +0.5814 [+0.5734, +0.5897] | +0.5851 [+0.5768, +0.5938] |
| model_minus_persistence | -0.0000 [-0.0427, +0.0445] | +0.0167 [-0.0324, +0.0634] |
| model_minus_linear | -0.0217 [-0.0473, +0.0030] | -0.0018 [-0.0247, +0.0193] |
| model_minus_tree | -0.0252 [-0.0466, -0.0034] | -0.0077 [-0.0270, +0.0103] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5417 [+0.5157, +0.5687] | +0.5505 [+0.5242, +0.5740] |
| persistence | +0.4847 [+0.4605, +0.5093] | +0.4906 [+0.4577, +0.5224] |
| linear | +0.5348 [+0.5207, +0.5501] | +0.5379 [+0.5218, +0.5540] |
| tree | +0.5503 [+0.5350, +0.5666] | +0.5558 [+0.5373, +0.5737] |
| null | +0.5095 [+0.4855, +0.5335] | +0.5176 [+0.4908, +0.5435] |
| positive_control | +0.6885 [+0.6831, +0.6939] | +0.6898 [+0.6845, +0.6956] |
| model_minus_persistence | +0.0570 [+0.0222, +0.0920] | +0.0599 [+0.0176, +0.0997] |
| model_minus_linear | +0.0069 [-0.0140, +0.0273] | +0.0126 [-0.0057, +0.0296] |
| model_minus_tree | -0.0086 [-0.0264, +0.0087] | -0.0053 [-0.0207, +0.0099] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.661; top-decile net -2.26 [-21.60, +16.94]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25774 | +50.05 | +40.05 |
| 2 | 25774 | +11.60 | +1.59 |
| 3 | 25774 | +8.36 | -1.64 |
| 4 | 25774 | -2.19 | -12.20 |
| 5 | 25774 | -5.02 | -15.02 |
| 6 | 25774 | -7.54 | -17.54 |
| 7 | 25774 | -6.44 | -16.44 |
| 8 | 25774 | -7.89 | -17.89 |
| 9 | 25774 | -5.09 | -15.09 |
| 10 | 25774 | +7.74 | -2.26 |

**late**: monotonicity -0.054; top-decile net -12.97 [-44.33, +16.34]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | +15.39 | +5.39 |
| 2 | 25440 | +2.08 | -7.92 |
| 3 | 25440 | -14.84 | -24.84 |
| 4 | 25440 | -16.96 | -26.96 |
| 5 | 25440 | -11.93 | -21.93 |
| 6 | 25440 | -11.51 | -21.51 |
| 7 | 25440 | -8.04 | -18.04 |
| 8 | 25440 | -11.84 | -21.84 |
| 9 | 25440 | -9.05 | -19.05 |
| 10 | 25440 | -2.98 | -12.97 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5013 [+0.4715, +0.5302] | +0.5062 [+0.4757, +0.5353] |
| bbw_hi=True | +0.4709 [+0.4312, +0.5110] | +0.4997 [+0.4621, +0.5347] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4803 [+0.4470, +0.5164] | +0.5024 [+0.4686, +0.5333] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4933 [+0.4477, +0.5425] | +0.5229 [+0.4728, +0.5695] |
| pair=AVAX/USDT | +0.4721 [+0.4265, +0.5179] | +0.4927 [+0.4494, +0.5350] |
| pair=BCH/USDT | +0.4824 [+0.4347, +0.5305] | +0.5157 [+0.4714, +0.5591] |
| pair=DOT/USDT | +0.4818 [+0.4323, +0.5291] | +0.4913 [+0.4450, +0.5325] |
| pair=LINK/USDT | +0.4789 [+0.4342, +0.5254] | +0.5040 [+0.4571, +0.5486] |
| pair=LTC/USDT | +0.4814 [+0.4366, +0.5259] | +0.5192 [+0.4663, +0.5675] |
| pair=NEAR/USDT | +0.4742 [+0.4247, +0.5233] | +0.5058 [+0.4586, +0.5528] |
| pair=SOL/USDT | +0.4657 [+0.4178, +0.5150] | +0.4924 [+0.4481, +0.5372] |
| pair=XRP/USDT | +0.4872 [+0.4387, +0.5349] | +0.4958 [+0.4484, +0.5399] |
| pair=ZEC/USDT | +0.4819 [+0.4349, +0.5309] | +0.4943 [+0.4432, +0.5453] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4803 [+0.4470, +0.5164] | +0.5024 [+0.4686, +0.5333] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5004 [+0.4654, +0.5331] | +0.5152 [+0.4816, +0.5473] |
| volreg_on=True | +0.4565 [+0.4026, +0.5097] | +0.4912 [+0.4446, +0.5379] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| at_mlp/f02 | +0.044831 | False | -0.021331 | unavailable | unavailable |
| at_mlp/f04 | +0.041557 | False | -0.064608 | unavailable | unavailable |
| at_mlp/f06 | +0.054344 | False | -0.015157 | unavailable | unavailable |
| at_mlp/f08 | +0.051638 | False | -0.024081 | unavailable | unavailable |
| at_mlp/f11 | +0.062393 | False | -0.005319 | unavailable | unavailable |
| at_mlp/f14 | +0.043534 | False | -0.013864 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 257740, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha a2157b01b07222fd; commit 63e1cf09; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

