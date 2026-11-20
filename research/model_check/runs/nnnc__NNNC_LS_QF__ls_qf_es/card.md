# Model card: nnnc / NNNC_LS_QF / plan ls_qf_es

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
- label agreement: +0.996088 (minimum 0.995)
- replay agreement: ls_qf_es/f02 pass (3465 bars, max diff +0.00000000), ls_qf_es/f03 pass (3850 bars, max diff +0.00000000), ls_qf_es/f04 pass (3850 bars, max diff +0.00000000), ls_qf_es/f05 pass (3850 bars, max diff +0.00000000), ls_qf_es/f06 pass (3850 bars, max diff +0.00000000), ls_qf_es/f07 pass (3850 bars, max diff +0.00000000), ls_qf_es/f08 pass (3850 bars, max diff +0.00000000), ls_qf_es/f09 pass (3850 bars, max diff +0.00000000), ls_qf_es/f10 pass (3850 bars, max diff +0.00000000), ls_qf_es/f11 pass (3850 bars, max diff +0.00000000), ls_qf_es/f12 pass (3850 bars, max diff +0.00000000), ls_qf_es/f13 pass (3850 bars, max diff +0.00000000), ls_qf_es/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ls_qf_es/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ls_qf_es/f02 0.000, ls_qf_es/f03 0.000, ls_qf_es/f04 0.000, ls_qf_es/f05 0.000, ls_qf_es/f06 0.000, ls_qf_es/f07 0.000, ls_qf_es/f08 0.000, ls_qf_es/f09 0.000, ls_qf_es/f10 0.000, ls_qf_es/f11 0.000, ls_qf_es/f12 0.000, ls_qf_es/f13 0.000, ls_qf_es/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5144 [+0.4794, +0.5512] | +0.4930 [+0.4606, +0.5235] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5166 [+0.4939, +0.5405] | +0.4953 [+0.4734, +0.5165] |
| tree | +0.5160 [+0.4862, +0.5475] | +0.5015 [+0.4743, +0.5274] |
| null | +0.5057 [+0.4717, +0.5408] | +0.5006 [+0.4697, +0.5321] |
| positive_control | +0.5730 [+0.5628, +0.5834] | +0.5751 [+0.5663, +0.5847] |
| model_minus_persistence | +0.0287 [-0.0124, +0.0711] | +0.0116 [-0.0299, +0.0525] |
| model_minus_linear | -0.0022 [-0.0232, +0.0189] | -0.0024 [-0.0170, +0.0120] |
| model_minus_tree | -0.0015 [-0.0119, +0.0085] | -0.0085 [-0.0180, +0.0003] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6548 [+0.6309, +0.6788] | +0.6095 [+0.5849, +0.6326] |
| persistence | +0.5115 [+0.4892, +0.5356] | +0.4950 [+0.4705, +0.5185] |
| linear | +0.6051 [+0.5874, +0.6222] | +0.5738 [+0.5561, +0.5908] |
| tree | +0.6362 [+0.6150, +0.6567] | +0.6003 [+0.5795, +0.6193] |
| null | +0.5411 [+0.5137, +0.5675] | +0.5351 [+0.5103, +0.5593] |
| positive_control | +0.7387 [+0.7347, +0.7429] | +0.7340 [+0.7305, +0.7377] |
| model_minus_persistence | +0.1433 [+0.1107, +0.1745] | +0.1145 [+0.0807, +0.1477] |
| model_minus_linear | +0.0496 [+0.0365, +0.0625] | +0.0357 [+0.0249, +0.0466] |
| model_minus_tree | +0.0186 [+0.0107, +0.0260] | +0.0092 [+0.0020, +0.0158] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.915; top-decile net +25.66 [-1.43, +52.59]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -10.38 | -20.38 |
| 2 | 51694 | -4.23 | -14.23 |
| 3 | 51694 | +2.21 | -7.79 |
| 4 | 51694 | +4.92 | -5.08 |
| 5 | 51694 | +3.10 | -6.90 |
| 6 | 51694 | +2.00 | -8.00 |
| 7 | 51694 | +8.32 | -1.68 |
| 8 | 51694 | +23.02 | +13.02 |
| 9 | 51694 | +33.73 | +23.73 |
| 10 | 51694 | +35.66 | +25.66 |

**late**: monotonicity +0.200; top-decile net +8.89 [-25.48, +45.46]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +3.43 | -6.57 |
| 2 | 60000 | -3.62 | -13.62 |
| 3 | 60000 | -5.29 | -15.29 |
| 4 | 60001 | -14.23 | -24.23 |
| 5 | 59999 | -15.34 | -25.34 |
| 6 | 60000 | -12.55 | -22.55 |
| 7 | 60000 | -13.54 | -23.54 |
| 8 | 60000 | -6.08 | -16.08 |
| 9 | 60000 | +6.39 | -3.60 |
| 10 | 60000 | +18.89 | +8.89 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5042 [+0.4710, +0.5395] | +0.4831 [+0.4497, +0.5153] |
| bbw_hi=True | +0.5132 [+0.4736, +0.5515] | +0.5042 [+0.4686, +0.5369] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5144 [+0.4794, +0.5512] | +0.4930 [+0.4606, +0.5235] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5140 [+0.4675, +0.5608] | +0.4893 [+0.4466, +0.5294] |
| pair=AVAX/USDT | +0.5401 [+0.4919, +0.5894] | +0.4843 [+0.4399, +0.5262] |
| pair=BCH/USDT | +0.5020 [+0.4592, +0.5486] | +0.5002 [+0.4571, +0.5408] |
| pair=DOT/USDT | +0.5168 [+0.4648, +0.5673] | +0.4890 [+0.4461, +0.5299] |
| pair=LINK/USDT | +0.5004 [+0.4522, +0.5484] | +0.4813 [+0.4345, +0.5231] |
| pair=LTC/USDT | +0.5039 [+0.4564, +0.5524] | +0.4924 [+0.4454, +0.5373] |
| pair=NEAR/USDT | +0.5239 [+0.4745, +0.5721] | +0.4961 [+0.4548, +0.5348] |
| pair=SOL/USDT | +0.5229 [+0.4751, +0.5712] | +0.4884 [+0.4452, +0.5294] |
| pair=XRP/USDT | +0.5263 [+0.4783, +0.5769] | +0.4976 [+0.4538, +0.5405] |
| pair=ZEC/USDT | +0.5268 [+0.4868, +0.5683] | +0.5123 [+0.4725, +0.5524] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5144 [+0.4794, +0.5512] | +0.4930 [+0.4606, +0.5235] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4953 [+0.4619, +0.5310] | +0.4859 [+0.4508, +0.5179] |
| volreg_on=True | +0.5217 [+0.4748, +0.5679] | +0.5071 [+0.4646, +0.5494] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ls_qf_es/f02 | +0.056192 | False | +0.011971 | unavailable | unavailable |
| ls_qf_es/f03 | +0.067360 | False | +0.026626 | unavailable | unavailable |
| ls_qf_es/f04 | +0.064179 | False | +0.009977 | unavailable | unavailable |
| ls_qf_es/f05 | +0.059799 | False | +0.007241 | unavailable | unavailable |
| ls_qf_es/f06 | +0.060983 | False | +0.030349 | unavailable | unavailable |
| ls_qf_es/f07 | +0.069512 | False | +0.038318 | unavailable | unavailable |
| ls_qf_es/f08 | +0.050437 | False | +0.000948 | unavailable | unavailable |
| ls_qf_es/f09 | +0.058553 | False | +0.003475 | unavailable | unavailable |
| ls_qf_es/f10 | +0.062092 | False | -0.024953 | unavailable | unavailable |
| ls_qf_es/f11 | +0.065372 | False | +0.016546 | unavailable | unavailable |
| ls_qf_es/f12 | +0.064249 | False | +0.011612 | unavailable | unavailable |
| ls_qf_es/f13 | +0.070152 | False | +0.003478 | unavailable | unavailable |
| ls_qf_es/f14 | +0.069760 | False | +0.019281 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 44216696f7ecadcb; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

