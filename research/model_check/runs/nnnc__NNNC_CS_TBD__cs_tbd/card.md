# Model card: nnnc / NNNC_CS_TBD / plan cs_tbd

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | no |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: cs_tbd/f02 pass (3465 bars, max diff +0.00000000), cs_tbd/f03 pass (3850 bars, max diff +0.00000000), cs_tbd/f04 pass (3850 bars, max diff +0.00000000), cs_tbd/f05 pass (3850 bars, max diff +0.00000000), cs_tbd/f06 pass (3850 bars, max diff +0.00000000), cs_tbd/f07 pass (3850 bars, max diff +0.00000000), cs_tbd/f08 pass (3850 bars, max diff +0.00000000), cs_tbd/f09 pass (3850 bars, max diff +0.00000000), cs_tbd/f10 pass (3850 bars, max diff +0.00000000), cs_tbd/f11 pass (3850 bars, max diff +0.00000000), cs_tbd/f12 pass (3850 bars, max diff +0.00000000), cs_tbd/f13 pass (3850 bars, max diff +0.00000000), cs_tbd/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['cs_tbd/f02']
- warm-up parity (share of test bars with incomplete causal-input history): cs_tbd/f02 0.000, cs_tbd/f03 0.000, cs_tbd/f04 0.000, cs_tbd/f05 0.000, cs_tbd/f06 0.000, cs_tbd/f07 0.000, cs_tbd/f08 0.000, cs_tbd/f09 0.000, cs_tbd/f10 0.000, cs_tbd/f11 0.000, cs_tbd/f12 0.000, cs_tbd/f13 0.000, cs_tbd/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5190 [+0.4937, +0.5456] | +0.5062 [+0.4883, +0.5240] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5082 [+0.4951, +0.5213] | +0.5067 [+0.4944, +0.5182] |
| tree | +0.5063 [+0.4916, +0.5209] | +0.5157 [+0.5026, +0.5278] |
| null | +0.5026 [+0.4803, +0.5260] | +0.5010 [+0.4838, +0.5193] |
| positive_control | +0.5851 [+0.5789, +0.5917] | +0.5833 [+0.5779, +0.5887] |
| model_minus_persistence | +0.0333 [-0.0040, +0.0709] | +0.0249 [-0.0061, +0.0546] |
| model_minus_linear | +0.0109 [-0.0229, +0.0453] | -0.0006 [-0.0254, +0.0240] |
| model_minus_tree | +0.0127 [-0.0226, +0.0487] | -0.0095 [-0.0345, +0.0163] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5068 [+0.4874, +0.5257] | +0.5054 [+0.4909, +0.5201] |
| persistence | +0.4905 [+0.4718, +0.5104] | +0.4816 [+0.4596, +0.5021] |
| linear | +0.5367 [+0.5264, +0.5470] | +0.5385 [+0.5281, +0.5480] |
| tree | +0.5501 [+0.5384, +0.5621] | +0.5621 [+0.5502, +0.5729] |
| null | +0.4998 [+0.4819, +0.5186] | +0.4977 [+0.4834, +0.5124] |
| positive_control | +0.6897 [+0.6855, +0.6940] | +0.6886 [+0.6849, +0.6923] |
| model_minus_persistence | +0.0163 [-0.0124, +0.0449] | +0.0239 [-0.0005, +0.0477] |
| model_minus_linear | -0.0299 [-0.0544, -0.0054] | -0.0331 [-0.0529, -0.0132] |
| model_minus_tree | -0.0433 [-0.0691, -0.0171] | -0.0567 [-0.0781, -0.0352] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +1.000; top-decile net +54.27 [+24.92, +84.38]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51695 | -10.32 | -20.32 |
| 2 | 51693 | -6.57 | -16.57 |
| 3 | 51694 | -3.76 | -13.76 |
| 4 | 51695 | -0.68 | -10.68 |
| 5 | 51693 | +0.91 | -9.09 |
| 6 | 51695 | +3.09 | -6.91 |
| 7 | 51694 | +8.56 | -1.44 |
| 8 | 51694 | +17.22 | +7.22 |
| 9 | 51693 | +25.65 | +15.65 |
| 10 | 51694 | +64.27 | +54.27 |

**late**: monotonicity +0.818; top-decile net +4.27 [-23.79, +31.37]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -6.62 | -16.61 |
| 2 | 60001 | -14.46 | -24.46 |
| 3 | 59999 | -10.79 | -20.79 |
| 4 | 60000 | -8.28 | -18.28 |
| 5 | 60001 | -7.43 | -17.43 |
| 6 | 59999 | -7.21 | -17.21 |
| 7 | 60001 | -3.95 | -13.95 |
| 8 | 60000 | -3.62 | -13.62 |
| 9 | 60000 | +6.13 | -3.87 |
| 10 | 59999 | +14.27 | +4.27 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5069 [+0.4834, +0.5313] | +0.5024 [+0.4828, +0.5221] |
| bbw_hi=True | +0.5206 [+0.4892, +0.5520] | +0.5102 [+0.4907, +0.5290] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5173 [+0.4927, +0.5422] | +0.5055 [+0.4881, +0.5230] |
| candidate=True | +0.5319 [+0.3150, +0.7517] | +0.5341 [+0.4433, +0.6248] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5273 [+0.4922, +0.5638] | +0.5133 [+0.4867, +0.5391] |
| pair=AVAX/USDT | +0.5197 [+0.4851, +0.5536] | +0.4944 [+0.4676, +0.5211] |
| pair=BCH/USDT | +0.5172 [+0.4838, +0.5516] | +0.5124 [+0.4882, +0.5377] |
| pair=DOT/USDT | +0.5183 [+0.4830, +0.5547] | +0.5065 [+0.4813, +0.5315] |
| pair=LINK/USDT | +0.5068 [+0.4738, +0.5385] | +0.5046 [+0.4785, +0.5294] |
| pair=LTC/USDT | +0.5099 [+0.4764, +0.5440] | +0.5048 [+0.4773, +0.5319] |
| pair=NEAR/USDT | +0.5195 [+0.4857, +0.5544] | +0.5120 [+0.4847, +0.5386] |
| pair=SOL/USDT | +0.5235 [+0.4905, +0.5558] | +0.4930 [+0.4655, +0.5196] |
| pair=XRP/USDT | +0.5322 [+0.4960, +0.5700] | +0.5107 [+0.4824, +0.5384] |
| pair=ZEC/USDT | +0.5367 [+0.5033, +0.5679] | +0.5118 [+0.4817, +0.5433] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5190 [+0.4937, +0.5456] | +0.5062 [+0.4883, +0.5240] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5013 [+0.4767, +0.5270] | +0.5053 [+0.4856, +0.5255] |
| volreg_on=True | +0.5317 [+0.4951, +0.5698] | +0.5087 [+0.4821, +0.5359] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| cs_tbd/f02 | +0.006264 | False | +0.147569 | unavailable | unavailable |
| cs_tbd/f03 | +0.006852 | False | +0.251801 | unavailable | unavailable |
| cs_tbd/f04 | +0.009119 | False | +0.202803 | unavailable | unavailable |
| cs_tbd/f05 | +0.005649 | False | +0.235834 | unavailable | unavailable |
| cs_tbd/f06 | +0.006097 | False | +0.449717 | unavailable | unavailable |
| cs_tbd/f07 | +0.009519 | False | +0.302726 | unavailable | unavailable |
| cs_tbd/f08 | +0.006525 | False | +0.025977 | unavailable | unavailable |
| cs_tbd/f09 | +0.018829 | False | +0.029654 | unavailable | unavailable |
| cs_tbd/f10 | +0.016248 | False | -0.011256 | unavailable | unavailable |
| cs_tbd/f11 | +0.017076 | False | +0.091409 | unavailable | unavailable |
| cs_tbd/f12 | +0.015775 | False | +0.089637 | unavailable | unavailable |
| cs_tbd/f13 | +0.015877 | False | +0.010825 | unavailable | unavailable |
| cs_tbd/f14 | +0.013451 | False | +0.130580 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 1e96c187e94e5678; commit abc6281d; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

