# Model card: nnnc / NNNC_CS_ARO / plan cs_aro_s2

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
- replay agreement: cs_aro_s2/f02 pass (3465 bars, max diff +0.00000000), cs_aro_s2/f03 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f04 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f05 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f06 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f07 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f08 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f09 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f10 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f11 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f12 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f13 pass (3850 bars, max diff +0.00000000), cs_aro_s2/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['cs_aro_s2/f02']
- warm-up parity (share of test bars with incomplete causal-input history): cs_aro_s2/f02 0.000, cs_aro_s2/f03 0.000, cs_aro_s2/f04 0.000, cs_aro_s2/f05 0.000, cs_aro_s2/f06 0.000, cs_aro_s2/f07 0.000, cs_aro_s2/f08 0.000, cs_aro_s2/f09 0.000, cs_aro_s2/f10 0.000, cs_aro_s2/f11 0.000, cs_aro_s2/f12 0.000, cs_aro_s2/f13 0.000, cs_aro_s2/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5095 [+0.4790, +0.5400] | +0.5058 [+0.4760, +0.5350] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5273 [+0.5077, +0.5474] | +0.5163 [+0.4958, +0.5354] |
| tree | +0.5240 [+0.4994, +0.5493] | +0.5086 [+0.4826, +0.5321] |
| null | +0.4912 [+0.4616, +0.5234] | +0.4987 [+0.4694, +0.5272] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0238 [-0.0245, +0.0718] | +0.0244 [-0.0239, +0.0723] |
| model_minus_linear | -0.0177 [-0.0411, +0.0062] | -0.0106 [-0.0343, +0.0118] |
| model_minus_tree | -0.0144 [-0.0371, +0.0100] | -0.0028 [-0.0269, +0.0215] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9671 [+0.9610, +0.9731] | +0.9610 [+0.9559, +0.9661] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9258 [+0.9195, +0.9322] | +0.9260 [+0.9204, +0.9320] |
| tree | +0.9669 [+0.9620, +0.9720] | +0.9604 [+0.9561, +0.9646] |
| null | +0.5071 [+0.4814, +0.5331] | +0.5617 [+0.5402, +0.5814] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6447 [+0.6187, +0.6695] | +0.6768 [+0.6546, +0.6979] |
| model_minus_linear | +0.0413 [+0.0372, +0.0457] | +0.0351 [+0.0312, +0.0387] |
| model_minus_tree | +0.0002 [-0.0020, +0.0024] | +0.0006 [-0.0008, +0.0021] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.952; top-decile net +60.82 [+30.18, +90.59]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -7.96 | -17.96 |
| 2 | 51694 | -5.37 | -15.37 |
| 3 | 51694 | +0.01 | -9.99 |
| 4 | 51694 | +0.16 | -9.84 |
| 5 | 51694 | +4.45 | -5.55 |
| 6 | 51694 | +10.72 | +0.72 |
| 7 | 51694 | +6.71 | -3.29 |
| 8 | 51694 | +4.84 | -5.16 |
| 9 | 51694 | +13.99 | +3.99 |
| 10 | 51694 | +70.82 | +60.82 |

**late**: monotonicity +0.648; top-decile net +16.43 [-18.75, +50.21]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -13.00 | -23.00 |
| 2 | 60001 | -9.23 | -19.23 |
| 3 | 59999 | -7.79 | -17.79 |
| 4 | 60000 | -7.07 | -17.07 |
| 5 | 60000 | -5.10 | -15.10 |
| 6 | 60000 | -6.49 | -16.49 |
| 7 | 60000 | -3.19 | -13.19 |
| 8 | 60000 | -13.42 | -23.42 |
| 9 | 60000 | -3.07 | -13.07 |
| 10 | 60000 | +26.43 | +16.43 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4870 [+0.4441, +0.5310] | +0.5004 [+0.4585, +0.5401] |
| bbw_hi=True | +0.5203 [+0.4904, +0.5491] | +0.5166 [+0.4866, +0.5425] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5076 [+0.4777, +0.5374] | +0.5050 [+0.4757, +0.5337] |
| candidate=True | +0.5584 [+0.3770, +0.7510] | +0.5554 [+0.4756, +0.6332] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5183 [+0.4854, +0.5518] | +0.5109 [+0.4766, +0.5444] |
| pair=AVAX/USDT | +0.5044 [+0.4636, +0.5439] | +0.4951 [+0.4577, +0.5312] |
| pair=BCH/USDT | +0.5173 [+0.4823, +0.5534] | +0.5081 [+0.4724, +0.5437] |
| pair=DOT/USDT | +0.4992 [+0.4599, +0.5397] | +0.4995 [+0.4662, +0.5343] |
| pair=LINK/USDT | +0.4948 [+0.4533, +0.5357] | +0.4938 [+0.4535, +0.5294] |
| pair=LTC/USDT | +0.4959 [+0.4516, +0.5398] | +0.5113 [+0.4721, +0.5467] |
| pair=NEAR/USDT | +0.5251 [+0.4922, +0.5594] | +0.5121 [+0.4785, +0.5436] |
| pair=SOL/USDT | +0.5162 [+0.4745, +0.5565] | +0.4937 [+0.4561, +0.5307] |
| pair=XRP/USDT | +0.5014 [+0.4591, +0.5450] | +0.5077 [+0.4694, +0.5458] |
| pair=ZEC/USDT | +0.5370 [+0.5070, +0.5683] | +0.5285 [+0.4935, +0.5642] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5095 [+0.4790, +0.5400] | +0.5058 [+0.4760, +0.5350] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4906 [+0.4518, +0.5320] | +0.4991 [+0.4625, +0.5349] |
| volreg_on=True | +0.5249 [+0.4858, +0.5650] | +0.5180 [+0.4792, +0.5559] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| cs_aro_s2/f02 | +0.193490 | False | +0.006454 | unavailable | unavailable |
| cs_aro_s2/f03 | +0.250235 | False | +0.005534 | unavailable | unavailable |
| cs_aro_s2/f04 | +0.288952 | False | +0.006756 | unavailable | unavailable |
| cs_aro_s2/f05 | +0.265717 | False | +0.006622 | unavailable | unavailable |
| cs_aro_s2/f06 | +0.274561 | False | +0.007207 | unavailable | unavailable |
| cs_aro_s2/f07 | +0.308952 | False | +0.007306 | unavailable | unavailable |
| cs_aro_s2/f08 | +0.328662 | False | +0.001159 | unavailable | unavailable |
| cs_aro_s2/f09 | +0.272081 | False | +0.004408 | unavailable | unavailable |
| cs_aro_s2/f10 | +0.254407 | False | +0.001015 | unavailable | unavailable |
| cs_aro_s2/f11 | +0.308775 | False | +0.004109 | unavailable | unavailable |
| cs_aro_s2/f12 | +0.292154 | False | +0.004518 | unavailable | unavailable |
| cs_aro_s2/f13 | +0.246677 | False | -0.001470 | unavailable | unavailable |
| cs_aro_s2/f14 | +0.212542 | False | +0.005356 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha afd12094c35a23cd; commit 12a1e716; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

