# Model card: nnnc / NNNC_NI_B32 / plan ni_b32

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
- replay agreement: ni_b32/f02 pass (3465 bars, max diff +0.00000000), ni_b32/f03 pass (3850 bars, max diff +0.00000000), ni_b32/f04 pass (3850 bars, max diff +0.00000000), ni_b32/f05 pass (3850 bars, max diff +0.00000000), ni_b32/f06 pass (3850 bars, max diff +0.00000000), ni_b32/f07 pass (3850 bars, max diff +0.00000000), ni_b32/f08 pass (3850 bars, max diff +0.00000000), ni_b32/f09 pass (3850 bars, max diff +0.00000000), ni_b32/f10 pass (3850 bars, max diff +0.00000000), ni_b32/f11 pass (3850 bars, max diff +0.00000000), ni_b32/f12 pass (3850 bars, max diff +0.00000000), ni_b32/f13 pass (3850 bars, max diff +0.00000000), ni_b32/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ni_b32/f02', 'ni_b32/f03', 'ni_b32/f04', 'ni_b32/f05', 'ni_b32/f06', 'ni_b32/f07', 'ni_b32/f08', 'ni_b32/f09', 'ni_b32/f10', 'ni_b32/f11', 'ni_b32/f12', 'ni_b32/f13', 'ni_b32/f14']
- warm-up parity (share of test bars with incomplete causal-input history): ni_b32/f02 0.000, ni_b32/f03 0.000, ni_b32/f04 0.000, ni_b32/f05 0.000, ni_b32/f06 0.000, ni_b32/f07 0.000, ni_b32/f08 0.000, ni_b32/f09 0.000, ni_b32/f10 0.000, ni_b32/f11 0.000, ni_b32/f12 0.000, ni_b32/f13 0.000, ni_b32/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5175 [+0.4886, +0.5484] | +0.5070 [+0.4755, +0.5359] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5271 [+0.5075, +0.5473] | +0.5168 [+0.4962, +0.5359] |
| tree | +0.5205 [+0.4919, +0.5498] | +0.5095 [+0.4829, +0.5339] |
| null | +0.4983 [+0.4698, +0.5276] | +0.5009 [+0.4709, +0.5295] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0317 [-0.0143, +0.0746] | +0.0257 [-0.0207, +0.0700] |
| model_minus_linear | -0.0096 [-0.0307, +0.0113] | -0.0098 [-0.0337, +0.0131] |
| model_minus_tree | -0.0031 [-0.0213, +0.0157] | -0.0025 [-0.0179, +0.0127] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9666 [+0.9605, +0.9725] | +0.9611 [+0.9561, +0.9662] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9254 [+0.9184, +0.9321] | +0.9247 [+0.9189, +0.9310] |
| tree | +0.9672 [+0.9620, +0.9725] | +0.9606 [+0.9562, +0.9648] |
| null | +0.5384 [+0.5184, +0.5597] | +0.5927 [+0.5750, +0.6101] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6441 [+0.6180, +0.6691] | +0.6769 [+0.6546, +0.6986] |
| model_minus_linear | +0.0412 [+0.0376, +0.0451] | +0.0365 [+0.0330, +0.0397] |
| model_minus_tree | -0.0006 [-0.0027, +0.0013] | +0.0006 [-0.0011, +0.0023] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.952; top-decile net +60.12 [+29.12, +90.06]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -9.14 | -19.14 |
| 2 | 51694 | -4.70 | -14.70 |
| 3 | 51694 | -3.30 | -13.30 |
| 4 | 51694 | +1.89 | -8.11 |
| 5 | 51694 | +3.94 | -6.06 |
| 6 | 51694 | +13.51 | +3.51 |
| 7 | 51694 | +6.03 | -3.97 |
| 8 | 51694 | +5.12 | -4.88 |
| 9 | 51694 | +14.90 | +4.90 |
| 10 | 51694 | +70.12 | +60.12 |

**late**: monotonicity +0.224; top-decile net +16.79 [-17.53, +50.22]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -19.21 | -29.21 |
| 2 | 60000 | -1.64 | -11.64 |
| 3 | 60000 | -0.20 | -10.20 |
| 4 | 60000 | -5.59 | -15.59 |
| 5 | 60000 | -8.09 | -18.09 |
| 6 | 60000 | -8.90 | -18.90 |
| 7 | 60000 | -4.29 | -14.29 |
| 8 | 60000 | -16.15 | -26.15 |
| 9 | 60001 | -4.67 | -14.67 |
| 10 | 59999 | +26.79 | +16.79 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4982 [+0.4573, +0.5397] | +0.5083 [+0.4655, +0.5516] |
| bbw_hi=True | +0.5253 [+0.4961, +0.5535] | +0.5143 [+0.4841, +0.5417] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5175 [+0.4886, +0.5484] | +0.5069 [+0.4755, +0.5359] |
| candidate=True | unavailable | +0.4464 [+0.0142, +0.8114] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5250 [+0.4903, +0.5600] | +0.5051 [+0.4705, +0.5382] |
| pair=AVAX/USDT | +0.5153 [+0.4775, +0.5526] | +0.5063 [+0.4653, +0.5437] |
| pair=BCH/USDT | +0.5218 [+0.4862, +0.5580] | +0.5177 [+0.4803, +0.5522] |
| pair=DOT/USDT | +0.5161 [+0.4769, +0.5564] | +0.5065 [+0.4722, +0.5401] |
| pair=LINK/USDT | +0.5103 [+0.4714, +0.5500] | +0.4915 [+0.4484, +0.5296] |
| pair=LTC/USDT | +0.4956 [+0.4518, +0.5393] | +0.5097 [+0.4664, +0.5514] |
| pair=NEAR/USDT | +0.5288 [+0.4932, +0.5640] | +0.5107 [+0.4782, +0.5414] |
| pair=SOL/USDT | +0.5263 [+0.4858, +0.5659] | +0.5018 [+0.4607, +0.5401] |
| pair=XRP/USDT | +0.5146 [+0.4711, +0.5592] | +0.5109 [+0.4691, +0.5506] |
| pair=ZEC/USDT | +0.5408 [+0.5109, +0.5714] | +0.5206 [+0.4865, +0.5566] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5175 [+0.4886, +0.5484] | +0.5070 [+0.4755, +0.5359] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4964 [+0.4613, +0.5319] | +0.5029 [+0.4663, +0.5387] |
| volreg_on=True | +0.5337 [+0.4973, +0.5715] | +0.5171 [+0.4783, +0.5542] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ni_b32/f02 | +0.196985 | False | +0.006559 | unavailable | unavailable |
| ni_b32/f03 | +0.253918 | False | +0.005565 | unavailable | unavailable |
| ni_b32/f04 | +0.288711 | False | +0.006888 | unavailable | unavailable |
| ni_b32/f05 | +0.265635 | False | +0.006658 | unavailable | unavailable |
| ni_b32/f06 | +0.274075 | False | +0.007017 | unavailable | unavailable |
| ni_b32/f07 | +0.310833 | False | +0.007060 | unavailable | unavailable |
| ni_b32/f08 | +0.328183 | False | +0.001078 | unavailable | unavailable |
| ni_b32/f09 | +0.272479 | False | +0.004370 | unavailable | unavailable |
| ni_b32/f10 | +0.253680 | False | +0.001101 | unavailable | unavailable |
| ni_b32/f11 | +0.308274 | False | +0.003985 | unavailable | unavailable |
| ni_b32/f12 | +0.287487 | False | +0.004614 | unavailable | unavailable |
| ni_b32/f13 | +0.246840 | False | -0.001429 | unavailable | unavailable |
| ni_b32/f14 | +0.213243 | False | +0.005298 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 2068308d2e40773f; commit d592d83c; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

