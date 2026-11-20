# Model card: nnnc / NNNC_NI_OF_TRG / plan ni_of_trg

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
- replay agreement: ni_of_trg/f02 pass (3465 bars, max diff +0.00000000), ni_of_trg/f03 pass (3850 bars, max diff +0.00000000), ni_of_trg/f04 pass (3850 bars, max diff +0.00000000), ni_of_trg/f05 pass (3850 bars, max diff +0.00000000), ni_of_trg/f06 pass (3850 bars, max diff +0.00000000), ni_of_trg/f07 pass (3850 bars, max diff +0.00000000), ni_of_trg/f08 pass (3850 bars, max diff +0.00000000), ni_of_trg/f09 pass (3850 bars, max diff +0.00000000), ni_of_trg/f10 pass (3850 bars, max diff +0.00000000), ni_of_trg/f11 pass (3850 bars, max diff +0.00000000), ni_of_trg/f12 pass (3850 bars, max diff +0.00000000), ni_of_trg/f13 pass (3850 bars, max diff +0.00000000), ni_of_trg/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ni_of_trg/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ni_of_trg/f02 0.000, ni_of_trg/f03 0.000, ni_of_trg/f04 0.000, ni_of_trg/f05 0.000, ni_of_trg/f06 0.000, ni_of_trg/f07 0.000, ni_of_trg/f08 0.000, ni_of_trg/f09 0.000, ni_of_trg/f10 0.000, ni_of_trg/f11 0.000, ni_of_trg/f12 0.000, ni_of_trg/f13 0.000, ni_of_trg/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5151 [+0.4851, +0.5467] | +0.5033 [+0.4757, +0.5291] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5273 [+0.5078, +0.5475] | +0.5161 [+0.4955, +0.5352] |
| tree | +0.5199 [+0.4938, +0.5467] | +0.5068 [+0.4804, +0.5308] |
| null | +0.4972 [+0.4661, +0.5306] | +0.4996 [+0.4749, +0.5252] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0294 [-0.0166, +0.0727] | +0.0220 [-0.0228, +0.0646] |
| model_minus_linear | -0.0122 [-0.0358, +0.0140] | -0.0129 [-0.0314, +0.0064] |
| model_minus_tree | -0.0048 [-0.0231, +0.0149] | -0.0035 [-0.0210, +0.0139] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9674 [+0.9609, +0.9735] | +0.9609 [+0.9559, +0.9658] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9261 [+0.9198, +0.9325] | +0.9257 [+0.9201, +0.9317] |
| tree | +0.9667 [+0.9617, +0.9719] | +0.9604 [+0.9561, +0.9646] |
| null | +0.5176 [+0.4930, +0.5438] | +0.5867 [+0.5690, +0.6045] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6449 [+0.6193, +0.6694] | +0.6767 [+0.6548, +0.6974] |
| model_minus_linear | +0.0412 [+0.0371, +0.0456] | +0.0352 [+0.0308, +0.0393] |
| model_minus_tree | +0.0007 [-0.0017, +0.0029] | +0.0005 [-0.0010, +0.0020] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.915; top-decile net +62.15 [+32.80, +90.59]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -5.03 | -15.03 |
| 2 | 51694 | -0.53 | -10.53 |
| 3 | 51694 | -1.11 | -11.11 |
| 4 | 51694 | -2.42 | -12.42 |
| 5 | 51694 | -0.03 | -10.03 |
| 6 | 51694 | +6.61 | -3.39 |
| 7 | 51694 | +10.74 | +0.74 |
| 8 | 51694 | +5.02 | -4.98 |
| 9 | 51694 | +12.97 | +2.97 |
| 10 | 51694 | +72.15 | +62.15 |

**late**: monotonicity +0.067; top-decile net +17.22 [-16.91, +49.91]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60001 | -5.75 | -15.75 |
| 2 | 59999 | +0.12 | -9.88 |
| 3 | 60000 | -3.53 | -13.53 |
| 4 | 60000 | -12.18 | -22.18 |
| 5 | 60000 | -15.24 | -25.25 |
| 6 | 60000 | -9.81 | -19.81 |
| 7 | 60000 | -2.79 | -12.79 |
| 8 | 60000 | -16.25 | -26.25 |
| 9 | 60000 | -3.73 | -13.73 |
| 10 | 60000 | +27.22 | +17.22 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4956 [+0.4496, +0.5419] | +0.4999 [+0.4655, +0.5363] |
| bbw_hi=True | +0.5233 [+0.4945, +0.5518] | +0.5134 [+0.4850, +0.5404] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5151 [+0.4851, +0.5467] | +0.5032 [+0.4756, +0.5291] |
| candidate=True | +0.4815 [-0.3668, +0.9338] | +0.4519 [+0.1120, +0.6949] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5251 [+0.4886, +0.5596] | +0.4980 [+0.4640, +0.5306] |
| pair=AVAX/USDT | +0.5156 [+0.4753, +0.5555] | +0.5045 [+0.4682, +0.5376] |
| pair=BCH/USDT | +0.5167 [+0.4814, +0.5533] | +0.5113 [+0.4760, +0.5442] |
| pair=DOT/USDT | +0.5135 [+0.4728, +0.5565] | +0.5020 [+0.4701, +0.5343] |
| pair=LINK/USDT | +0.5062 [+0.4643, +0.5500] | +0.4905 [+0.4541, +0.5245] |
| pair=LTC/USDT | +0.4922 [+0.4461, +0.5373] | +0.5072 [+0.4689, +0.5454] |
| pair=NEAR/USDT | +0.5300 [+0.4970, +0.5650] | +0.5084 [+0.4757, +0.5392] |
| pair=SOL/USDT | +0.5265 [+0.4843, +0.5703] | +0.5003 [+0.4662, +0.5323] |
| pair=XRP/USDT | +0.5037 [+0.4601, +0.5512] | +0.5039 [+0.4673, +0.5399] |
| pair=ZEC/USDT | +0.5390 [+0.5080, +0.5701] | +0.5180 [+0.4850, +0.5531] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5151 [+0.4851, +0.5467] | +0.5033 [+0.4757, +0.5291] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4963 [+0.4582, +0.5366] | +0.4965 [+0.4655, +0.5264] |
| volreg_on=True | +0.5296 [+0.4910, +0.5692] | +0.5161 [+0.4800, +0.5518] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ni_of_trg/f02 | +0.196559 | False | +0.006327 | unavailable | unavailable |
| ni_of_trg/f03 | +0.249438 | False | +0.005517 | unavailable | unavailable |
| ni_of_trg/f04 | +0.288809 | False | +0.006780 | unavailable | unavailable |
| ni_of_trg/f05 | +0.265893 | False | +0.006720 | unavailable | unavailable |
| ni_of_trg/f06 | +0.273514 | False | +0.007404 | unavailable | unavailable |
| ni_of_trg/f07 | +0.310262 | False | +0.007302 | unavailable | unavailable |
| ni_of_trg/f08 | +0.327604 | False | +0.001145 | unavailable | unavailable |
| ni_of_trg/f09 | +0.271180 | False | +0.004569 | unavailable | unavailable |
| ni_of_trg/f10 | +0.253942 | False | +0.001029 | unavailable | unavailable |
| ni_of_trg/f11 | +0.304385 | False | +0.004356 | unavailable | unavailable |
| ni_of_trg/f12 | +0.286840 | False | +0.004571 | unavailable | unavailable |
| ni_of_trg/f13 | +0.245111 | False | -0.001493 | unavailable | unavailable |
| ni_of_trg/f14 | +0.212879 | False | +0.005328 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha b2c3435736d5e116; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

