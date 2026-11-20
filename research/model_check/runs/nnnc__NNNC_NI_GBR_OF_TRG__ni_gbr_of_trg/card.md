# Model card: nnnc / NNNC_NI_GBR_OF_TRG / plan ni_gbr_of_trg

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | yes |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: ni_gbr_of_trg/f02 pass (3465 bars, max diff +0.00000000), ni_gbr_of_trg/f03 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f04 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f05 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f06 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f07 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f08 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f09 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f10 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f11 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f12 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f13 pass (3850 bars, max diff +0.00000000), ni_gbr_of_trg/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ni_gbr_of_trg/f02', 'ni_gbr_of_trg/f03', 'ni_gbr_of_trg/f04', 'ni_gbr_of_trg/f05', 'ni_gbr_of_trg/f06', 'ni_gbr_of_trg/f07', 'ni_gbr_of_trg/f08', 'ni_gbr_of_trg/f09', 'ni_gbr_of_trg/f10', 'ni_gbr_of_trg/f11', 'ni_gbr_of_trg/f12', 'ni_gbr_of_trg/f13', 'ni_gbr_of_trg/f14']
- warm-up parity (share of test bars with incomplete causal-input history): ni_gbr_of_trg/f02 0.000, ni_gbr_of_trg/f03 0.000, ni_gbr_of_trg/f04 0.000, ni_gbr_of_trg/f05 0.000, ni_gbr_of_trg/f06 0.000, ni_gbr_of_trg/f07 0.000, ni_gbr_of_trg/f08 0.000, ni_gbr_of_trg/f09 0.000, ni_gbr_of_trg/f10 0.000, ni_gbr_of_trg/f11 0.000, ni_gbr_of_trg/f12 0.000, ni_gbr_of_trg/f13 0.000, ni_gbr_of_trg/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5279 [+0.5060, +0.5494] | +0.5078 [+0.4811, +0.5330] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5134 [+0.4980, +0.5297] | +0.5126 [+0.5016, +0.5236] |
| tree | +0.5134 [+0.4914, +0.5369] | +0.5075 [+0.4906, +0.5231] |
| null | +0.5060 [+0.4848, +0.5286] | +0.5007 [+0.4762, +0.5251] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0421 [-0.0008, +0.0827] | +0.0264 [-0.0193, +0.0718] |
| model_minus_linear | +0.0145 [-0.0024, +0.0314] | -0.0049 [-0.0276, +0.0164] |
| model_minus_tree | +0.0145 [-0.0046, +0.0326] | +0.0002 [-0.0203, +0.0194] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9611 [+0.9556, +0.9667] | +0.9565 [+0.9519, +0.9613] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.6811 [+0.6697, +0.6921] | +0.6764 [+0.6668, +0.6861] |
| tree | +0.7360 [+0.7220, +0.7490] | +0.7196 [+0.7080, +0.7315] |
| null | +0.5328 [+0.5128, +0.5532] | +0.5737 [+0.5561, +0.5923] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6387 [+0.6127, +0.6639] | +0.6723 [+0.6497, +0.6940] |
| model_minus_linear | +0.2801 [+0.2717, +0.2887] | +0.2801 [+0.2727, +0.2872] |
| model_minus_tree | +0.2251 [+0.2160, +0.2353] | +0.2369 [+0.2281, +0.2457] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.855; top-decile net +59.49 [+28.63, +89.14]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +5.83 | -4.17 |
| 2 | 51694 | -3.92 | -13.92 |
| 3 | 51694 | -6.67 | -16.67 |
| 4 | 51694 | -2.10 | -12.10 |
| 5 | 51694 | +0.51 | -9.49 |
| 6 | 51694 | +6.40 | -3.60 |
| 7 | 51694 | +7.22 | -2.77 |
| 8 | 51694 | +6.46 | -3.54 |
| 9 | 51694 | +15.15 | +5.15 |
| 10 | 51694 | +69.49 | +59.49 |

**late**: monotonicity +0.151; top-decile net +15.02 [-18.74, +47.69]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -13.41 | -23.41 |
| 2 | 60000 | -6.25 | -16.25 |
| 3 | 60000 | -5.26 | -15.26 |
| 4 | 60000 | -4.36 | -14.36 |
| 5 | 60000 | -5.32 | -15.32 |
| 6 | 60000 | -7.89 | -17.89 |
| 7 | 60000 | -7.83 | -17.83 |
| 8 | 60000 | -9.93 | -19.93 |
| 9 | 60001 | -6.71 | -16.70 |
| 10 | 59999 | +25.02 | +15.02 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5235 [+0.4955, +0.5508] | +0.5002 [+0.4622, +0.5386] |
| bbw_hi=True | +0.5298 [+0.5033, +0.5552] | +0.5168 [+0.4889, +0.5423] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5279 [+0.5060, +0.5494] | +0.5077 [+0.4812, +0.5329] |
| candidate=True | +0.7778 [-0.2361, +1.8116] | +0.6418 [+0.4044, +0.8712] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5307 [+0.5029, +0.5588] | +0.5118 [+0.4817, +0.5402] |
| pair=AVAX/USDT | +0.5271 [+0.4974, +0.5550] | +0.5032 [+0.4704, +0.5345] |
| pair=BCH/USDT | +0.5366 [+0.5065, +0.5667] | +0.5201 [+0.4887, +0.5507] |
| pair=DOT/USDT | +0.5225 [+0.4936, +0.5508] | +0.5081 [+0.4762, +0.5387] |
| pair=LINK/USDT | +0.5063 [+0.4739, +0.5355] | +0.4925 [+0.4580, +0.5249] |
| pair=LTC/USDT | +0.5290 [+0.4972, +0.5590] | +0.5084 [+0.4712, +0.5437] |
| pair=NEAR/USDT | +0.5359 [+0.5072, +0.5643] | +0.5166 [+0.4867, +0.5470] |
| pair=SOL/USDT | +0.5266 [+0.4969, +0.5555] | +0.4956 [+0.4620, +0.5269] |
| pair=XRP/USDT | +0.5335 [+0.5039, +0.5636] | +0.5053 [+0.4692, +0.5399] |
| pair=ZEC/USDT | +0.5495 [+0.5250, +0.5747] | +0.5191 [+0.4902, +0.5477] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5279 [+0.5060, +0.5494] | +0.5078 [+0.4811, +0.5330] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5162 [+0.4911, +0.5410] | +0.5054 [+0.4734, +0.5367] |
| volreg_on=True | +0.5369 [+0.5039, +0.5689] | +0.5141 [+0.4789, +0.5490] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ni_gbr_of_trg/f02 | +0.195239 | False | +0.006606 | unavailable | unavailable |
| ni_gbr_of_trg/f03 | +0.250017 | False | +0.005476 | unavailable | unavailable |
| ni_gbr_of_trg/f04 | +0.282304 | False | +0.006579 | unavailable | unavailable |
| ni_gbr_of_trg/f05 | +0.254704 | False | +0.006701 | unavailable | unavailable |
| ni_gbr_of_trg/f06 | +0.266116 | False | +0.007787 | unavailable | unavailable |
| ni_gbr_of_trg/f07 | +0.298062 | False | +0.007819 | unavailable | unavailable |
| ni_gbr_of_trg/f08 | +0.309877 | False | +0.000318 | unavailable | unavailable |
| ni_gbr_of_trg/f09 | +0.264471 | False | +0.003960 | unavailable | unavailable |
| ni_gbr_of_trg/f10 | +0.249678 | False | +0.000871 | unavailable | unavailable |
| ni_gbr_of_trg/f11 | +0.296860 | False | +0.004045 | unavailable | unavailable |
| ni_gbr_of_trg/f12 | +0.277654 | False | +0.004403 | unavailable | unavailable |
| ni_gbr_of_trg/f13 | +0.244770 | False | -0.000886 | unavailable | unavailable |
| ni_gbr_of_trg/f14 | +0.212220 | False | +0.005886 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha ad37fa9ec407ffba; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

