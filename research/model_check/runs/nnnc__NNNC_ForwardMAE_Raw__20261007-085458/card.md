# Model card: nnnc / NNNC_ForwardMAE_Raw / plan 20261007-085458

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
- label agreement: +0.999999 (minimum 0.995)
- replay agreement: 20261007-085458/f02 pass (3465 bars, max diff +0.00000000), 20261007-085458/f03 pass (3850 bars, max diff +0.00000000), 20261007-085458/f04 pass (3850 bars, max diff +0.00000000), 20261007-085458/f05 pass (3850 bars, max diff +0.00000000), 20261007-085458/f06 pass (3850 bars, max diff +0.00000000), 20261007-085458/f07 pass (3850 bars, max diff +0.00000000), 20261007-085458/f08 pass (3850 bars, max diff +0.00000000), 20261007-085458/f09 pass (3850 bars, max diff +0.00000000), 20261007-085458/f10 pass (3850 bars, max diff +0.00000000), 20261007-085458/f11 pass (3850 bars, max diff +0.00000000), 20261007-085458/f12 pass (3850 bars, max diff +0.00000000), 20261007-085458/f13 pass (3850 bars, max diff +0.00000000), 20261007-085458/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['20261007-085458/f02', '20261007-085458/f03', '20261007-085458/f04', '20261007-085458/f05', '20261007-085458/f06', '20261007-085458/f07', '20261007-085458/f08', '20261007-085458/f09', '20261007-085458/f10', '20261007-085458/f11', '20261007-085458/f12', '20261007-085458/f13', '20261007-085458/f14']
- warm-up parity (share of test bars with incomplete causal-input history): 20261007-085458/f02 0.000, 20261007-085458/f03 0.000, 20261007-085458/f04 0.000, 20261007-085458/f05 0.000, 20261007-085458/f06 0.000, 20261007-085458/f07 0.000, 20261007-085458/f08 0.000, 20261007-085458/f09 0.000, 20261007-085458/f10 0.000, 20261007-085458/f11 0.000, 20261007-085458/f12 0.000, 20261007-085458/f13 0.000, 20261007-085458/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5183 [+0.4873, +0.5499] | +0.5221 [+0.4947, +0.5468] |
| persistence | +0.4683 [+0.4560, +0.4809] | +0.4758 [+0.4629, +0.4892] |
| linear | +0.5184 [+0.5007, +0.5364] | +0.5277 [+0.5153, +0.5398] |
| tree | +0.5214 [+0.4981, +0.5451] | +0.5223 [+0.5054, +0.5385] |
| null | +0.5039 [+0.4729, +0.5347] | +0.4984 [+0.4730, +0.5243] |
| positive_control | +0.5710 [+0.5644, +0.5776] | +0.5758 [+0.5704, +0.5813] |
| model_minus_persistence | +0.0500 [+0.0170, +0.0845] | +0.0463 [+0.0151, +0.0756] |
| model_minus_linear | -0.0001 [-0.0172, +0.0170] | -0.0056 [-0.0259, +0.0131] |
| model_minus_tree | -0.0032 [-0.0186, +0.0118] | -0.0002 [-0.0132, +0.0124] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6855 [+0.6679, +0.7027] | +0.6546 [+0.6395, +0.6680] |
| persistence | +0.4681 [+0.4564, +0.4799] | +0.4578 [+0.4449, +0.4702] |
| linear | +0.5680 [+0.5540, +0.5820] | +0.5479 [+0.5377, +0.5579] |
| tree | +0.6171 [+0.6016, +0.6337] | +0.5929 [+0.5815, +0.6045] |
| null | +0.5620 [+0.5409, +0.5835] | +0.5514 [+0.5339, +0.5688] |
| positive_control | +0.7412 [+0.7380, +0.7441] | +0.7357 [+0.7332, +0.7384] |
| model_minus_persistence | +0.2174 [+0.1959, +0.2380] | +0.1969 [+0.1754, +0.2178] |
| model_minus_linear | +0.1174 [+0.1083, +0.1262] | +0.1067 [+0.0953, +0.1166] |
| model_minus_tree | +0.0684 [+0.0599, +0.0766] | +0.0618 [+0.0538, +0.0692] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.867; top-decile net +12.22 [+4.56, +20.30]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -1.94 | -11.94 |
| 2 | 51694 | -3.09 | -13.09 |
| 3 | 51695 | -3.80 | -13.80 |
| 4 | 51693 | +0.13 | -9.87 |
| 5 | 51694 | -2.02 | -12.03 |
| 6 | 51694 | -0.66 | -10.66 |
| 7 | 51694 | +1.24 | -8.76 |
| 8 | 51694 | +4.41 | -5.59 |
| 9 | 51694 | +9.44 | -0.56 |
| 10 | 51694 | +22.23 | +12.22 |

**late**: monotonicity +0.733; top-decile net +16.06 [+8.31, +23.37]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -4.34 | -14.34 |
| 2 | 60000 | -6.02 | -16.02 |
| 3 | 60000 | -7.43 | -17.43 |
| 4 | 60000 | -8.02 | -18.02 |
| 5 | 60000 | -7.15 | -17.15 |
| 6 | 60000 | -5.29 | -15.29 |
| 7 | 60000 | -3.72 | -13.72 |
| 8 | 60000 | -0.34 | -10.34 |
| 9 | 60000 | +6.02 | -3.98 |
| 10 | 60000 | +26.06 | +16.06 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5095 [+0.4788, +0.5421] | +0.5115 [+0.4836, +0.5385] |
| bbw_hi=True | +0.5178 [+0.4846, +0.5493] | +0.5293 [+0.5034, +0.5517] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5175 [+0.4869, +0.5492] | +0.5212 [+0.4940, +0.5455] |
| candidate=True | +0.5262 [+0.4586, +0.5964] | +0.5119 [+0.4620, +0.5640] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5507 [+0.5162, +0.5884] | +0.5744 [+0.5484, +0.5993] |
| pair=AVAX/USDT | +0.5240 [+0.4812, +0.5649] | +0.5151 [+0.4762, +0.5502] |
| pair=BCH/USDT | +0.5317 [+0.4933, +0.5721] | +0.5520 [+0.5215, +0.5803] |
| pair=DOT/USDT | +0.5153 [+0.4685, +0.5616] | +0.5402 [+0.5091, +0.5708] |
| pair=LINK/USDT | +0.5105 [+0.4659, +0.5528] | +0.5106 [+0.4704, +0.5467] |
| pair=LTC/USDT | +0.5144 [+0.4698, +0.5592] | +0.5044 [+0.4632, +0.5440] |
| pair=NEAR/USDT | +0.5351 [+0.4951, +0.5746] | +0.5558 [+0.5264, +0.5826] |
| pair=SOL/USDT | +0.5090 [+0.4656, +0.5540] | +0.5054 [+0.4616, +0.5438] |
| pair=XRP/USDT | +0.5257 [+0.4817, +0.5743] | +0.5049 [+0.4623, +0.5447] |
| pair=ZEC/USDT | +0.5595 [+0.5324, +0.5871] | +0.5466 [+0.5189, +0.5736] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5183 [+0.4873, +0.5499] | +0.5221 [+0.4947, +0.5468] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5078 [+0.4754, +0.5409] | +0.5107 [+0.4822, +0.5376] |
| volreg_on=True | +0.5192 [+0.4762, +0.5583] | +0.5381 [+0.5077, +0.5676] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| 20261007-085458/f02 | +0.053788 | False | +0.012617 | unavailable | unavailable |
| 20261007-085458/f03 | +0.071778 | False | +0.006347 | unavailable | unavailable |
| 20261007-085458/f04 | +0.066676 | False | +0.007657 | unavailable | unavailable |
| 20261007-085458/f05 | +0.072338 | False | +0.006730 | unavailable | unavailable |
| 20261007-085458/f06 | +0.067391 | False | +0.010088 | unavailable | unavailable |
| 20261007-085458/f07 | +0.073833 | False | +0.012168 | unavailable | unavailable |
| 20261007-085458/f08 | +0.058653 | False | +0.014975 | unavailable | unavailable |
| 20261007-085458/f09 | +0.064306 | False | +0.010713 | unavailable | unavailable |
| 20261007-085458/f10 | +0.065521 | False | +0.003899 | unavailable | unavailable |
| 20261007-085458/f11 | +0.066883 | False | +0.009317 | unavailable | unavailable |
| 20261007-085458/f12 | +0.083246 | False | +0.017413 | unavailable | unavailable |
| 20261007-085458/f13 | +0.079711 | False | +0.009201 | unavailable | unavailable |
| 20261007-085458/f14 | +0.081627 | False | +0.009219 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 370b0b4b18f6ab04; commit 84612a44; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

