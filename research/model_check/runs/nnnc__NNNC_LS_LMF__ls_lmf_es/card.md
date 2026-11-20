# Model card: nnnc / NNNC_LS_LMF / plan ls_lmf_es

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | yes |
| early_ci_above_chance | yes |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | yes |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: ls_lmf_es/f02 pass (3465 bars, max diff +0.00000000), ls_lmf_es/f03 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f04 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f05 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f06 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f07 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f08 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f09 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f10 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f11 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f12 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f13 pass (3850 bars, max diff +0.00000000), ls_lmf_es/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ls_lmf_es/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ls_lmf_es/f02 0.000, ls_lmf_es/f03 0.000, ls_lmf_es/f04 0.000, ls_lmf_es/f05 0.000, ls_lmf_es/f06 0.000, ls_lmf_es/f07 0.000, ls_lmf_es/f08 0.000, ls_lmf_es/f09 0.000, ls_lmf_es/f10 0.000, ls_lmf_es/f11 0.000, ls_lmf_es/f12 0.000, ls_lmf_es/f13 0.000, ls_lmf_es/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5141 [+0.5086, +0.5196] | +0.5127 [+0.5062, +0.5186] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5198 [+0.5090, +0.5307] | +0.5135 [+0.5033, +0.5240] |
| tree | +0.5151 [+0.5070, +0.5237] | +0.5134 [+0.5046, +0.5220] |
| null | +0.5019 [+0.4962, +0.5077] | +0.4985 [+0.4923, +0.5047] |
| positive_control | +0.5385 [+0.5349, +0.5424] | +0.5463 [+0.5428, +0.5502] |
| model_minus_persistence | +0.0284 [-0.0006, +0.0563] | +0.0313 [+0.0021, +0.0624] |
| model_minus_linear | -0.0056 [-0.0135, +0.0019] | -0.0008 [-0.0084, +0.0068] |
| model_minus_tree | -0.0010 [-0.0056, +0.0038] | -0.0007 [-0.0058, +0.0047] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.7891 [+0.7837, +0.7947] | +0.7599 [+0.7546, +0.7649] |
| persistence | +0.4286 [+0.4140, +0.4434] | +0.4301 [+0.4140, +0.4456] |
| linear | +0.7441 [+0.7383, +0.7497] | +0.7264 [+0.7203, +0.7326] |
| tree | +0.7916 [+0.7869, +0.7963] | +0.7843 [+0.7791, +0.7894] |
| null | +0.5160 [+0.5114, +0.5206] | +0.5320 [+0.5277, +0.5363] |
| positive_control | +0.7962 [+0.7934, +0.7987] | +0.7715 [+0.7691, +0.7741] |
| model_minus_persistence | +0.3605 [+0.3443, +0.3773] | +0.3298 [+0.3118, +0.3481] |
| model_minus_linear | +0.0450 [+0.0387, +0.0515] | +0.0335 [+0.0269, +0.0395] |
| model_minus_tree | -0.0025 [-0.0079, +0.0030] | -0.0244 [-0.0301, -0.0184] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.661; top-decile net +24.44 [+3.85, +43.33]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +2.94 | -7.06 |
| 2 | 51694 | +3.72 | -6.28 |
| 3 | 51694 | +5.05 | -4.95 |
| 4 | 51694 | +9.63 | -0.37 |
| 5 | 51694 | +3.50 | -6.50 |
| 6 | 51694 | +0.54 | -9.46 |
| 7 | 51694 | +17.57 | +7.57 |
| 8 | 51694 | +8.17 | -1.83 |
| 9 | 51694 | +12.81 | +2.81 |
| 10 | 51694 | +34.44 | +24.44 |

**late**: monotonicity +0.612; top-decile net +2.77 [-18.77, +22.99]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -11.68 | -21.68 |
| 2 | 60000 | -13.03 | -23.03 |
| 3 | 60000 | -9.35 | -19.35 |
| 4 | 60000 | -6.38 | -16.38 |
| 5 | 60000 | -15.72 | -25.72 |
| 6 | 60000 | -18.75 | -28.75 |
| 7 | 60000 | +22.11 | +12.11 |
| 8 | 60000 | -1.29 | -11.29 |
| 9 | 60000 | -0.62 | -10.62 |
| 10 | 60000 | +12.77 | +2.77 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5133 [+0.5070, +0.5201] | +0.5109 [+0.5041, +0.5176] |
| bbw_hi=True | +0.5147 [+0.5075, +0.5218] | +0.5142 [+0.5057, +0.5221] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5141 [+0.5086, +0.5196] | +0.5127 [+0.5062, +0.5186] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5238 [+0.5112, +0.5366] | +0.5256 [+0.5122, +0.5393] |
| pair=AVAX/USDT | +0.5106 [+0.5007, +0.5199] | +0.4996 [+0.4896, +0.5087] |
| pair=BCH/USDT | +0.5277 [+0.5172, +0.5379] | +0.5272 [+0.5155, +0.5378] |
| pair=DOT/USDT | +0.5067 [+0.4975, +0.5160] | +0.5204 [+0.5097, +0.5315] |
| pair=LINK/USDT | +0.5007 [+0.4911, +0.5100] | +0.5006 [+0.4908, +0.5102] |
| pair=LTC/USDT | +0.5069 [+0.4976, +0.5160] | +0.5151 [+0.5056, +0.5239] |
| pair=NEAR/USDT | +0.5145 [+0.5037, +0.5251] | +0.5282 [+0.5152, +0.5406] |
| pair=SOL/USDT | +0.5046 [+0.4953, +0.5141] | +0.4949 [+0.4858, +0.5032] |
| pair=XRP/USDT | +0.5148 [+0.5057, +0.5242] | +0.5062 [+0.4970, +0.5149] |
| pair=ZEC/USDT | +0.5470 [+0.5343, +0.5588] | +0.5210 [+0.5056, +0.5359] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5141 [+0.5086, +0.5196] | +0.5127 [+0.5062, +0.5186] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5129 [+0.5059, +0.5200] | +0.5131 [+0.5050, +0.5204] |
| volreg_on=True | +0.5160 [+0.5076, +0.5245] | +0.5122 [+0.5023, +0.5226] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ls_lmf_es/f02 | +0.241932 | False | +0.001880 | unavailable | unavailable |
| ls_lmf_es/f03 | +0.260222 | False | +0.001232 | unavailable | unavailable |
| ls_lmf_es/f04 | +0.267578 | False | +0.002334 | unavailable | unavailable |
| ls_lmf_es/f05 | +0.260974 | False | +0.001721 | unavailable | unavailable |
| ls_lmf_es/f06 | +0.255917 | False | +0.003565 | unavailable | unavailable |
| ls_lmf_es/f07 | +0.259585 | False | +0.002700 | unavailable | unavailable |
| ls_lmf_es/f08 | +0.267298 | False | +0.002107 | unavailable | unavailable |
| ls_lmf_es/f09 | +0.250820 | False | +0.003072 | unavailable | unavailable |
| ls_lmf_es/f10 | +0.249885 | False | +0.002467 | unavailable | unavailable |
| ls_lmf_es/f11 | +0.254876 | False | +0.002502 | unavailable | unavailable |
| ls_lmf_es/f12 | +0.240748 | False | +0.004041 | unavailable | unavailable |
| ls_lmf_es/f13 | +0.242361 | False | +0.003004 | unavailable | unavailable |
| ls_lmf_es/f14 | +0.240476 | False | +0.001984 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha c292b53826850dc3; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

