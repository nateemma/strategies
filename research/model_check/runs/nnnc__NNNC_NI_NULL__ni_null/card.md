# Model card: nnnc / NNNC_NI_NULL / plan ni_null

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
- replay agreement: ni_null/f02 pass (3465 bars, max diff +0.00000000), ni_null/f03 pass (3850 bars, max diff +0.00000000), ni_null/f04 pass (3850 bars, max diff +0.00000000), ni_null/f05 pass (3850 bars, max diff +0.00000000), ni_null/f06 pass (3850 bars, max diff +0.00000000), ni_null/f07 pass (3850 bars, max diff +0.00000000), ni_null/f08 pass (3850 bars, max diff +0.00000000), ni_null/f09 pass (3850 bars, max diff +0.00000000), ni_null/f10 pass (3850 bars, max diff +0.00000000), ni_null/f11 pass (3850 bars, max diff +0.00000000), ni_null/f12 pass (3850 bars, max diff +0.00000000), ni_null/f13 pass (3850 bars, max diff +0.00000000), ni_null/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ni_null/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ni_null/f02 0.000, ni_null/f03 0.000, ni_null/f04 0.000, ni_null/f05 0.000, ni_null/f06 0.000, ni_null/f07 0.000, ni_null/f08 0.000, ni_null/f09 0.000, ni_null/f10 0.000, ni_null/f11 0.000, ni_null/f12 0.000, ni_null/f13 0.000, ni_null/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5164 [+0.4830, +0.5488] | +0.5010 [+0.4680, +0.5310] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5273 [+0.5077, +0.5474] | +0.5163 [+0.4958, +0.5354] |
| tree | +0.5240 [+0.4994, +0.5493] | +0.5086 [+0.4826, +0.5321] |
| null | +0.4992 [+0.4676, +0.5315] | +0.4939 [+0.4632, +0.5238] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0306 [-0.0172, +0.0770] | +0.0197 [-0.0294, +0.0673] |
| model_minus_linear | -0.0109 [-0.0359, +0.0154] | -0.0153 [-0.0386, +0.0084] |
| model_minus_tree | -0.0076 [-0.0289, +0.0146] | -0.0075 [-0.0234, +0.0080] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9679 [+0.9616, +0.9740] | +0.9607 [+0.9556, +0.9657] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9258 [+0.9195, +0.9322] | +0.9260 [+0.9204, +0.9320] |
| tree | +0.9669 [+0.9620, +0.9720] | +0.9604 [+0.9561, +0.9646] |
| null | +0.5329 [+0.5094, +0.5558] | +0.5928 [+0.5733, +0.6116] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6455 [+0.6198, +0.6701] | +0.6765 [+0.6543, +0.6975] |
| model_minus_linear | +0.0420 [+0.0380, +0.0466] | +0.0347 [+0.0307, +0.0386] |
| model_minus_tree | +0.0010 [-0.0011, +0.0029] | +0.0003 [-0.0012, +0.0017] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.867; top-decile net +62.14 [+32.15, +91.28]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -5.20 | -15.20 |
| 2 | 51694 | -3.81 | -13.80 |
| 3 | 51695 | +1.25 | -8.75 |
| 4 | 51693 | +3.76 | -6.24 |
| 5 | 51695 | +0.22 | -9.78 |
| 6 | 51693 | +7.90 | -2.10 |
| 7 | 51694 | +5.79 | -4.21 |
| 8 | 51694 | +3.52 | -6.48 |
| 9 | 51694 | +12.80 | +2.80 |
| 10 | 51694 | +72.14 | +62.14 |

**late**: monotonicity +0.273; top-decile net +16.27 [-18.16, +49.63]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -11.01 | -21.00 |
| 2 | 60000 | -6.11 | -16.11 |
| 3 | 60000 | -3.02 | -13.03 |
| 4 | 60000 | -7.63 | -17.63 |
| 5 | 60000 | -9.14 | -19.14 |
| 6 | 60000 | -11.67 | -21.67 |
| 7 | 60000 | +1.14 | -8.86 |
| 8 | 60000 | -17.39 | -27.39 |
| 9 | 60000 | -3.39 | -13.39 |
| 10 | 60000 | +26.27 | +16.27 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4970 [+0.4501, +0.5432] | +0.4922 [+0.4501, +0.5358] |
| bbw_hi=True | +0.5260 [+0.4960, +0.5548] | +0.5135 [+0.4826, +0.5422] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5163 [+0.4829, +0.5488] | +0.5010 [+0.4681, +0.5311] |
| candidate=True | +0.4609 [+0.1776, +0.6903] | +0.4985 [+0.3455, +0.6303] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5248 [+0.4881, +0.5608] | +0.5035 [+0.4683, +0.5370] |
| pair=AVAX/USDT | +0.5148 [+0.4739, +0.5544] | +0.4920 [+0.4522, +0.5298] |
| pair=BCH/USDT | +0.5216 [+0.4820, +0.5589] | +0.5126 [+0.4750, +0.5477] |
| pair=DOT/USDT | +0.5149 [+0.4729, +0.5567] | +0.5004 [+0.4644, +0.5344] |
| pair=LINK/USDT | +0.5113 [+0.4696, +0.5531] | +0.4846 [+0.4435, +0.5222] |
| pair=LTC/USDT | +0.4964 [+0.4507, +0.5411] | +0.5049 [+0.4637, +0.5429] |
| pair=NEAR/USDT | +0.5285 [+0.4933, +0.5637] | +0.5099 [+0.4763, +0.5413] |
| pair=SOL/USDT | +0.5229 [+0.4790, +0.5649] | +0.4848 [+0.4442, +0.5215] |
| pair=XRP/USDT | +0.5031 [+0.4592, +0.5498] | +0.5023 [+0.4596, +0.5406] |
| pair=ZEC/USDT | +0.5412 [+0.5097, +0.5726] | +0.5211 [+0.4843, +0.5577] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5164 [+0.4830, +0.5488] | +0.5010 [+0.4680, +0.5310] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4998 [+0.4577, +0.5397] | +0.4943 [+0.4574, +0.5317] |
| volreg_on=True | +0.5289 [+0.4889, +0.5694] | +0.5138 [+0.4734, +0.5543] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ni_null/f02 | +0.197208 | False | +0.006358 | unavailable | unavailable |
| ni_null/f03 | +0.253602 | False | +0.005479 | unavailable | unavailable |
| ni_null/f04 | +0.288402 | False | +0.006770 | unavailable | unavailable |
| ni_null/f05 | +0.266048 | False | +0.006768 | unavailable | unavailable |
| ni_null/f06 | +0.274016 | False | +0.007260 | unavailable | unavailable |
| ni_null/f07 | +0.312215 | False | +0.007260 | unavailable | unavailable |
| ni_null/f08 | +0.327497 | False | +0.001215 | unavailable | unavailable |
| ni_null/f09 | +0.271091 | False | +0.004552 | unavailable | unavailable |
| ni_null/f10 | +0.253173 | False | +0.000983 | unavailable | unavailable |
| ni_null/f11 | +0.307162 | False | +0.004092 | unavailable | unavailable |
| ni_null/f12 | +0.288721 | False | +0.004565 | unavailable | unavailable |
| ni_null/f13 | +0.246595 | False | -0.001448 | unavailable | unavailable |
| ni_null/f14 | +0.211718 | False | +0.005380 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha da5a0a5b3dc4660c; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

