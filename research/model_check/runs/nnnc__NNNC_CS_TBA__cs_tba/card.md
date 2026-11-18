# Model card: nnnc / NNNC_CS_TBA / plan cs_tba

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
- replay agreement: cs_tba/f02 pass (3465 bars, max diff +0.00000000), cs_tba/f03 pass (3850 bars, max diff +0.00000000), cs_tba/f04 pass (3850 bars, max diff +0.00000000), cs_tba/f05 pass (3850 bars, max diff +0.00000000), cs_tba/f06 pass (3850 bars, max diff +0.00000000), cs_tba/f07 pass (3850 bars, max diff +0.00000000), cs_tba/f08 pass (3850 bars, max diff +0.00000000), cs_tba/f09 pass (3850 bars, max diff +0.00000000), cs_tba/f10 pass (3850 bars, max diff +0.00000000), cs_tba/f11 pass (3850 bars, max diff +0.00000000), cs_tba/f12 pass (3850 bars, max diff +0.00000000), cs_tba/f13 pass (3850 bars, max diff +0.00000000), cs_tba/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['cs_tba/f02']
- warm-up parity (share of test bars with incomplete causal-input history): cs_tba/f02 0.000, cs_tba/f03 0.000, cs_tba/f04 0.000, cs_tba/f05 0.000, cs_tba/f06 0.000, cs_tba/f07 0.000, cs_tba/f08 0.000, cs_tba/f09 0.000, cs_tba/f10 0.000, cs_tba/f11 0.000, cs_tba/f12 0.000, cs_tba/f13 0.000, cs_tba/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4888 [+0.4638, +0.5135] | +0.5050 [+0.4852, +0.5243] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5082 [+0.4951, +0.5213] | +0.5067 [+0.4944, +0.5182] |
| tree | +0.5063 [+0.4916, +0.5209] | +0.5157 [+0.5026, +0.5278] |
| null | +0.5001 [+0.4760, +0.5220] | +0.5002 [+0.4800, +0.5203] |
| positive_control | +0.5851 [+0.5789, +0.5917] | +0.5833 [+0.5779, +0.5887] |
| model_minus_persistence | +0.0030 [-0.0315, +0.0362] | +0.0236 [-0.0085, +0.0568] |
| model_minus_linear | -0.0194 [-0.0374, -0.0013] | -0.0018 [-0.0150, +0.0118] |
| model_minus_tree | -0.0175 [-0.0329, -0.0026] | -0.0108 [-0.0217, +0.0007] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5463 [+0.5272, +0.5657] | +0.5552 [+0.5393, +0.5705] |
| persistence | +0.4905 [+0.4718, +0.5104] | +0.4816 [+0.4596, +0.5021] |
| linear | +0.5367 [+0.5264, +0.5470] | +0.5385 [+0.5281, +0.5480] |
| tree | +0.5501 [+0.5384, +0.5621] | +0.5621 [+0.5502, +0.5729] |
| null | +0.5085 [+0.4898, +0.5260] | +0.5172 [+0.5009, +0.5334] |
| positive_control | +0.6897 [+0.6855, +0.6940] | +0.6886 [+0.6849, +0.6923] |
| model_minus_persistence | +0.0558 [+0.0279, +0.0834] | +0.0736 [+0.0463, +0.1017] |
| model_minus_linear | +0.0096 [-0.0053, +0.0233] | +0.0167 [+0.0061, +0.0281] |
| model_minus_tree | -0.0038 [-0.0160, +0.0079] | -0.0069 [-0.0156, +0.0024] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.576; top-decile net -3.53 [-20.40, +13.01]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +52.72 | +42.72 |
| 2 | 51694 | +12.47 | +2.47 |
| 3 | 51694 | +14.60 | +4.60 |
| 4 | 51694 | +9.24 | -0.76 |
| 5 | 51694 | -0.53 | -10.53 |
| 6 | 51694 | -2.06 | -12.06 |
| 7 | 51694 | +0.73 | -9.27 |
| 8 | 51694 | +2.28 | -7.72 |
| 9 | 51694 | +2.45 | -7.55 |
| 10 | 51694 | +6.47 | -3.53 |

**late**: monotonicity -0.236; top-decile net +5.73 [-12.16, +22.34]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +5.23 | -4.77 |
| 2 | 60000 | +0.67 | -9.33 |
| 3 | 60000 | -3.01 | -13.01 |
| 4 | 60000 | -5.15 | -15.15 |
| 5 | 60000 | -11.46 | -21.46 |
| 6 | 60000 | -13.71 | -23.71 |
| 7 | 60000 | -14.97 | -24.97 |
| 8 | 60000 | -11.67 | -21.67 |
| 9 | 60000 | -3.61 | -13.61 |
| 10 | 60000 | +15.73 | +5.73 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5073 [+0.4874, +0.5253] | +0.5081 [+0.4925, +0.5237] |
| bbw_hi=True | +0.4839 [+0.4546, +0.5169] | +0.5006 [+0.4787, +0.5246] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4907 [+0.4663, +0.5148] | +0.5055 [+0.4867, +0.5242] |
| candidate=True | +0.4145 [+0.1517, +0.6346] | +0.4877 [+0.3474, +0.6344] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.4872 [+0.4509, +0.5244] | +0.5195 [+0.4879, +0.5507] |
| pair=AVAX/USDT | +0.4827 [+0.4505, +0.5167] | +0.4893 [+0.4607, +0.5183] |
| pair=BCH/USDT | +0.4909 [+0.4578, +0.5237] | +0.5192 [+0.4941, +0.5457] |
| pair=DOT/USDT | +0.4854 [+0.4516, +0.5194] | +0.5098 [+0.4828, +0.5374] |
| pair=LINK/USDT | +0.4846 [+0.4514, +0.5166] | +0.4979 [+0.4685, +0.5274] |
| pair=LTC/USDT | +0.5001 [+0.4687, +0.5332] | +0.5056 [+0.4750, +0.5363] |
| pair=NEAR/USDT | +0.4832 [+0.4495, +0.5182] | +0.5207 [+0.4889, +0.5522] |
| pair=SOL/USDT | +0.4675 [+0.4321, +0.5027] | +0.4840 [+0.4556, +0.5148] |
| pair=XRP/USDT | +0.4944 [+0.4582, +0.5296] | +0.4984 [+0.4716, +0.5278] |
| pair=ZEC/USDT | +0.5050 [+0.4705, +0.5411] | +0.5131 [+0.4788, +0.5475] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4888 [+0.4638, +0.5135] | +0.5050 [+0.4852, +0.5243] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5127 [+0.4882, +0.5359] | +0.5120 [+0.4924, +0.5303] |
| volreg_on=True | +0.4705 [+0.4354, +0.5097] | +0.4941 [+0.4636, +0.5240] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| cs_tba/f02 | +0.033677 | False | -0.041077 | unavailable | unavailable |
| cs_tba/f03 | +0.034520 | False | -0.001367 | unavailable | unavailable |
| cs_tba/f04 | +0.048198 | False | -0.055294 | unavailable | unavailable |
| cs_tba/f05 | +0.036264 | False | -0.024714 | unavailable | unavailable |
| cs_tba/f06 | +0.040535 | False | -0.031441 | unavailable | unavailable |
| cs_tba/f07 | +0.047250 | False | -0.035863 | unavailable | unavailable |
| cs_tba/f08 | +0.050138 | False | -0.042609 | unavailable | unavailable |
| cs_tba/f09 | +0.044347 | False | +0.016746 | unavailable | unavailable |
| cs_tba/f10 | +0.041879 | False | +0.018064 | unavailable | unavailable |
| cs_tba/f11 | +0.049636 | False | -0.013845 | unavailable | unavailable |
| cs_tba/f12 | +0.044884 | False | -0.019883 | unavailable | unavailable |
| cs_tba/f13 | +0.040021 | False | +0.038881 | unavailable | unavailable |
| cs_tba/f14 | +0.040421 | False | -0.020691 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha be0977dc0d077c95; commit abc6281d; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

