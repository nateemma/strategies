# Model card: nnnc / NNNC_LB_LEX / plan lb_lex

## Verdict (trading): **MODEL_PASS**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | yes |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | yes |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: lb_lex/f02 pass (3465 bars, max diff +0.00000000), lb_lex/f03 pass (3850 bars, max diff +0.00000000), lb_lex/f04 pass (3850 bars, max diff +0.00000000), lb_lex/f05 pass (3850 bars, max diff +0.00000000), lb_lex/f06 pass (3850 bars, max diff +0.00000000), lb_lex/f07 pass (3850 bars, max diff +0.00000000), lb_lex/f08 pass (3850 bars, max diff +0.00000000), lb_lex/f09 pass (3850 bars, max diff +0.00000000), lb_lex/f10 pass (3850 bars, max diff +0.00000000), lb_lex/f11 pass (3850 bars, max diff +0.00000000), lb_lex/f12 pass (3850 bars, max diff +0.00000000), lb_lex/f13 pass (3850 bars, max diff +0.00000000), lb_lex/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['lb_lex/f02']
- warm-up parity (share of test bars with incomplete causal-input history): lb_lex/f02 0.000, lb_lex/f03 0.000, lb_lex/f04 0.000, lb_lex/f05 0.000, lb_lex/f06 0.000, lb_lex/f07 0.000, lb_lex/f08 0.000, lb_lex/f09 0.000, lb_lex/f10 0.000, lb_lex/f11 0.000, lb_lex/f12 0.000, lb_lex/f13 0.000, lb_lex/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5200 [+0.5030, +0.5368] | +0.5169 [+0.5019, +0.5324] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5198 [+0.5021, +0.5368] | +0.5149 [+0.5009, +0.5290] |
| tree | +0.5174 [+0.5017, +0.5329] | +0.5133 [+0.4999, +0.5270] |
| null | +0.5057 [+0.4900, +0.5213] | +0.5066 [+0.4909, +0.5216] |
| positive_control | +0.5496 [+0.5443, +0.5550] | +0.5550 [+0.5500, +0.5601] |
| model_minus_persistence | +0.0343 [-0.0065, +0.0721] | +0.0356 [-0.0017, +0.0751] |
| model_minus_linear | +0.0002 [-0.0155, +0.0165] | +0.0020 [-0.0098, +0.0136] |
| model_minus_tree | +0.0026 [-0.0107, +0.0152] | +0.0037 [-0.0055, +0.0128] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5901 [+0.5771, +0.6031] | +0.5944 [+0.5826, +0.6061] |
| persistence | +0.4684 [+0.4515, +0.4867] | +0.4645 [+0.4454, +0.4824] |
| linear | +0.5666 [+0.5537, +0.5797] | +0.5739 [+0.5632, +0.5846] |
| tree | +0.5821 [+0.5701, +0.5953] | +0.5972 [+0.5856, +0.6081] |
| null | +0.5160 [+0.5048, +0.5274] | +0.5352 [+0.5234, +0.5463] |
| positive_control | +0.8032 [+0.8004, +0.8059] | +0.7876 [+0.7849, +0.7904] |
| model_minus_persistence | +0.1217 [+0.0926, +0.1491] | +0.1299 [+0.1033, +0.1583] |
| model_minus_linear | +0.0236 [+0.0133, +0.0337] | +0.0205 [+0.0118, +0.0289] |
| model_minus_tree | +0.0080 [-0.0009, +0.0169] | -0.0028 [-0.0110, +0.0052] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.988; top-decile net +31.67 [+12.09, +50.19]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -1.99 | -11.99 |
| 2 | 51694 | +0.27 | -9.73 |
| 3 | 51694 | +1.75 | -8.25 |
| 4 | 51694 | +3.06 | -6.94 |
| 5 | 51694 | +2.39 | -7.61 |
| 6 | 51694 | +8.16 | -1.84 |
| 7 | 51694 | +8.84 | -1.16 |
| 8 | 51694 | +14.04 | +4.04 |
| 9 | 51694 | +20.17 | +10.17 |
| 10 | 51694 | +41.67 | +31.67 |

**late**: monotonicity +0.697; top-decile net +19.32 [-3.79, +41.69]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -6.33 | -16.32 |
| 2 | 60000 | -10.96 | -20.96 |
| 3 | 60000 | -12.44 | -22.43 |
| 4 | 60000 | -10.77 | -20.77 |
| 5 | 60000 | -9.04 | -19.04 |
| 6 | 60000 | -9.96 | -19.96 |
| 7 | 60000 | -9.05 | -19.05 |
| 8 | 60000 | -3.08 | -13.08 |
| 9 | 60000 | +0.35 | -9.65 |
| 10 | 60000 | +29.32 | +19.32 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5123 [+0.4951, +0.5298] | +0.5093 [+0.4938, +0.5246] |
| bbw_hi=True | +0.5231 [+0.5006, +0.5443] | +0.5260 [+0.5072, +0.5446] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5200 [+0.5030, +0.5368] | +0.5169 [+0.5019, +0.5324] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5309 [+0.5012, +0.5593] | +0.5330 [+0.5080, +0.5586] |
| pair=AVAX/USDT | +0.5141 [+0.4865, +0.5400] | +0.4950 [+0.4688, +0.5220] |
| pair=BCH/USDT | +0.5431 [+0.5149, +0.5712] | +0.5335 [+0.5105, +0.5564] |
| pair=DOT/USDT | +0.5146 [+0.4878, +0.5406] | +0.5231 [+0.5008, +0.5471] |
| pair=LINK/USDT | +0.4997 [+0.4698, +0.5284] | +0.5047 [+0.4800, +0.5297] |
| pair=LTC/USDT | +0.5038 [+0.4725, +0.5341] | +0.5187 [+0.4919, +0.5460] |
| pair=NEAR/USDT | +0.5156 [+0.4887, +0.5450] | +0.5406 [+0.5150, +0.5651] |
| pair=SOL/USDT | +0.5187 [+0.4894, +0.5487] | +0.4982 [+0.4711, +0.5254] |
| pair=XRP/USDT | +0.5347 [+0.5056, +0.5638] | +0.5025 [+0.4741, +0.5293] |
| pair=ZEC/USDT | +0.5461 [+0.5177, +0.5759] | +0.5264 [+0.4967, +0.5551] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5200 [+0.5030, +0.5368] | +0.5169 [+0.5019, +0.5324] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5131 [+0.4938, +0.5319] | +0.5170 [+0.4989, +0.5350] |
| volreg_on=True | +0.5265 [+0.4992, +0.5531] | +0.5173 [+0.4927, +0.5416] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| lb_lex/f02 | +0.055963 | False | +0.010498 | unavailable | unavailable |
| lb_lex/f03 | +0.039649 | False | +0.022166 | unavailable | unavailable |
| lb_lex/f04 | +0.047442 | False | +0.027774 | unavailable | unavailable |
| lb_lex/f05 | +0.060394 | False | +0.028523 | unavailable | unavailable |
| lb_lex/f06 | +0.061124 | False | +0.023465 | unavailable | unavailable |
| lb_lex/f07 | +0.057534 | False | +0.020856 | unavailable | unavailable |
| lb_lex/f08 | +0.060298 | False | +0.005093 | unavailable | unavailable |
| lb_lex/f09 | +0.067267 | False | +0.038113 | unavailable | unavailable |
| lb_lex/f10 | +0.064515 | False | +0.019337 | unavailable | unavailable |
| lb_lex/f11 | +0.063494 | False | +0.010064 | unavailable | unavailable |
| lb_lex/f12 | +0.066564 | False | +0.018956 | unavailable | unavailable |
| lb_lex/f13 | +0.058548 | False | +0.010884 | unavailable | unavailable |
| lb_lex/f14 | +0.055330 | False | +0.011008 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha cde3ba69f83a1004; commit 63e1cf09; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

