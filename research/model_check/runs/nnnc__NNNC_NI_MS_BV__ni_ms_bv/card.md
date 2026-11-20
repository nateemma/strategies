# Model card: nnnc / NNNC_NI_MS_BV / plan ni_ms_bv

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
- replay agreement: ni_ms_bv/f02 pass (3465 bars, max diff +0.00000000), ni_ms_bv/f03 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f04 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f05 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f06 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f07 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f08 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f09 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f10 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f11 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f12 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f13 pass (3850 bars, max diff +0.00000000), ni_ms_bv/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ni_ms_bv/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ni_ms_bv/f02 0.000, ni_ms_bv/f03 0.000, ni_ms_bv/f04 0.000, ni_ms_bv/f05 0.000, ni_ms_bv/f06 0.000, ni_ms_bv/f07 0.000, ni_ms_bv/f08 0.000, ni_ms_bv/f09 0.000, ni_ms_bv/f10 0.000, ni_ms_bv/f11 0.000, ni_ms_bv/f12 0.000, ni_ms_bv/f13 0.000, ni_ms_bv/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5140 [+0.4834, +0.5454] | +0.4997 [+0.4714, +0.5281] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5280 [+0.5082, +0.5488] | +0.5168 [+0.4958, +0.5366] |
| tree | +0.5215 [+0.4968, +0.5476] | +0.5069 [+0.4788, +0.5330] |
| null | +0.4958 [+0.4651, +0.5292] | +0.4960 [+0.4696, +0.5237] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0282 [-0.0181, +0.0710] | +0.0184 [-0.0275, +0.0642] |
| model_minus_linear | -0.0140 [-0.0370, +0.0113] | -0.0171 [-0.0364, +0.0040] |
| model_minus_tree | -0.0075 [-0.0311, +0.0173] | -0.0072 [-0.0264, +0.0138] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9676 [+0.9611, +0.9740] | +0.9606 [+0.9552, +0.9660] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9255 [+0.9186, +0.9323] | +0.9250 [+0.9188, +0.9319] |
| tree | +0.9670 [+0.9614, +0.9727] | +0.9606 [+0.9556, +0.9657] |
| null | +0.5154 [+0.4911, +0.5408] | +0.5817 [+0.5632, +0.5996] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6452 [+0.6195, +0.6699] | +0.6764 [+0.6541, +0.6974] |
| model_minus_linear | +0.0421 [+0.0380, +0.0464] | +0.0355 [+0.0314, +0.0396] |
| model_minus_tree | +0.0006 [-0.0016, +0.0028] | +0.0000 [-0.0018, +0.0018] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.927; top-decile net +63.12 [+33.08, +92.08]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -4.88 | -14.88 |
| 2 | 51694 | -0.88 | -10.88 |
| 3 | 51694 | -1.69 | -11.69 |
| 4 | 51694 | -1.52 | -11.52 |
| 5 | 51694 | +0.89 | -9.11 |
| 6 | 51694 | +5.95 | -4.05 |
| 7 | 51694 | +10.85 | +0.85 |
| 8 | 51694 | +5.13 | -4.87 |
| 9 | 51694 | +11.41 | +1.41 |
| 10 | 51694 | +73.12 | +63.12 |

**late**: monotonicity +0.164; top-decile net +16.10 [-18.46, +49.41]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -6.46 | -16.46 |
| 2 | 60000 | -1.20 | -11.20 |
| 3 | 60000 | -3.02 | -13.02 |
| 4 | 60000 | -9.87 | -19.87 |
| 5 | 60000 | -16.18 | -26.18 |
| 6 | 60000 | -9.70 | -19.70 |
| 7 | 60000 | -2.44 | -12.44 |
| 8 | 60000 | -17.07 | -27.07 |
| 9 | 60000 | -2.11 | -12.11 |
| 10 | 60000 | +26.10 | +16.10 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4953 [+0.4503, +0.5408] | +0.4914 [+0.4509, +0.5345] |
| bbw_hi=True | +0.5222 [+0.4931, +0.5513] | +0.5122 [+0.4837, +0.5393] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5140 [+0.4834, +0.5454] | +0.4996 [+0.4713, +0.5279] |
| candidate=True | +0.5000 [-0.8000, +1.4286] | +0.5445 [+0.3530, +0.7057] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5239 [+0.4875, +0.5595] | +0.4975 [+0.4618, +0.5309] |
| pair=AVAX/USDT | +0.5137 [+0.4740, +0.5538] | +0.4973 [+0.4604, +0.5332] |
| pair=BCH/USDT | +0.5155 [+0.4795, +0.5525] | +0.5071 [+0.4725, +0.5420] |
| pair=DOT/USDT | +0.5114 [+0.4716, +0.5547] | +0.4976 [+0.4648, +0.5307] |
| pair=LINK/USDT | +0.5058 [+0.4645, +0.5499] | +0.4871 [+0.4498, +0.5237] |
| pair=LTC/USDT | +0.4915 [+0.4450, +0.5351] | +0.5019 [+0.4635, +0.5408] |
| pair=NEAR/USDT | +0.5271 [+0.4939, +0.5620] | +0.5064 [+0.4725, +0.5393] |
| pair=SOL/USDT | +0.5247 [+0.4820, +0.5667] | +0.4914 [+0.4546, +0.5274] |
| pair=XRP/USDT | +0.5046 [+0.4617, +0.5518] | +0.4989 [+0.4584, +0.5390] |
| pair=ZEC/USDT | +0.5387 [+0.5080, +0.5702] | +0.5192 [+0.4860, +0.5544] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5140 [+0.4834, +0.5454] | +0.4997 [+0.4714, +0.5281] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4957 [+0.4570, +0.5358] | +0.4897 [+0.4561, +0.5243] |
| volreg_on=True | +0.5283 [+0.4898, +0.5673] | +0.5152 [+0.4777, +0.5525] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ni_ms_bv/f02 | +0.197442 | False | +0.006278 | unavailable | unavailable |
| ni_ms_bv/f03 | +0.251358 | False | +0.005504 | unavailable | unavailable |
| ni_ms_bv/f04 | +0.289303 | False | +0.006802 | unavailable | unavailable |
| ni_ms_bv/f05 | +0.266236 | False | +0.006764 | unavailable | unavailable |
| ni_ms_bv/f06 | +0.272456 | False | +0.007399 | unavailable | unavailable |
| ni_ms_bv/f07 | +0.310198 | False | +0.007304 | unavailable | unavailable |
| ni_ms_bv/f08 | +0.327814 | False | +0.001193 | unavailable | unavailable |
| ni_ms_bv/f09 | +0.267769 | False | +0.004594 | unavailable | unavailable |
| ni_ms_bv/f10 | +0.254628 | False | +0.000992 | unavailable | unavailable |
| ni_ms_bv/f11 | +0.307919 | False | +0.004182 | unavailable | unavailable |
| ni_ms_bv/f12 | +0.287005 | False | +0.004565 | unavailable | unavailable |
| ni_ms_bv/f13 | +0.247697 | False | -0.001599 | unavailable | unavailable |
| ni_ms_bv/f14 | +0.213109 | False | +0.005363 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha c3b3cb4c2e4e196c; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

