# Model card: nnnc / NNNC_CS_AROV / plan cs_arov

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
- replay agreement: cs_arov/f02 pass (3465 bars, max diff +0.00000000), cs_arov/f03 pass (3850 bars, max diff +0.00000000), cs_arov/f04 pass (3850 bars, max diff +0.00000000), cs_arov/f05 pass (3850 bars, max diff +0.00000000), cs_arov/f06 pass (3850 bars, max diff +0.00000000), cs_arov/f07 pass (3850 bars, max diff +0.00000000), cs_arov/f08 pass (3850 bars, max diff +0.00000000), cs_arov/f09 pass (3850 bars, max diff +0.00000000), cs_arov/f10 pass (3850 bars, max diff +0.00000000), cs_arov/f11 pass (3850 bars, max diff +0.00000000), cs_arov/f12 pass (3850 bars, max diff +0.00000000), cs_arov/f13 pass (3850 bars, max diff +0.00000000), cs_arov/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['cs_arov/f02']
- warm-up parity (share of test bars with incomplete causal-input history): cs_arov/f02 0.000, cs_arov/f03 0.000, cs_arov/f04 0.000, cs_arov/f05 0.000, cs_arov/f06 0.000, cs_arov/f07 0.000, cs_arov/f08 0.000, cs_arov/f09 0.000, cs_arov/f10 0.000, cs_arov/f11 0.000, cs_arov/f12 0.000, cs_arov/f13 0.000, cs_arov/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5164 [+0.4873, +0.5463] | +0.5050 [+0.4767, +0.5314] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5273 [+0.5077, +0.5474] | +0.5163 [+0.4958, +0.5354] |
| tree | +0.5240 [+0.4994, +0.5493] | +0.5086 [+0.4826, +0.5321] |
| null | +0.4961 [+0.4671, +0.5279] | +0.4980 [+0.4703, +0.5236] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0307 [-0.0161, +0.0753] | +0.0237 [-0.0208, +0.0687] |
| model_minus_linear | -0.0108 [-0.0330, +0.0133] | -0.0113 [-0.0301, +0.0071] |
| model_minus_tree | -0.0075 [-0.0314, +0.0176] | -0.0035 [-0.0173, +0.0105] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9672 [+0.9608, +0.9735] | +0.9603 [+0.9552, +0.9655] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9258 [+0.9195, +0.9322] | +0.9260 [+0.9204, +0.9320] |
| tree | +0.9669 [+0.9620, +0.9720] | +0.9604 [+0.9561, +0.9646] |
| null | +0.5079 [+0.4842, +0.5331] | +0.5869 [+0.5687, +0.6049] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6448 [+0.6192, +0.6693] | +0.6761 [+0.6539, +0.6971] |
| model_minus_linear | +0.0413 [+0.0372, +0.0459] | +0.0343 [+0.0301, +0.0383] |
| model_minus_tree | +0.0003 [-0.0018, +0.0022] | -0.0001 [-0.0019, +0.0014] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.891; top-decile net +61.23 [+31.43, +90.79]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -4.33 | -14.33 |
| 2 | 51694 | -4.93 | -14.93 |
| 3 | 51694 | +0.66 | -9.35 |
| 4 | 51694 | +3.05 | -6.95 |
| 5 | 51695 | +3.22 | -6.78 |
| 6 | 51693 | +9.23 | -0.77 |
| 7 | 51694 | +2.01 | -7.99 |
| 8 | 51694 | +4.30 | -5.70 |
| 9 | 51694 | +13.94 | +3.94 |
| 10 | 51694 | +71.23 | +61.23 |

**late**: monotonicity +0.467; top-decile net +14.58 [-19.78, +48.51]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -11.68 | -21.68 |
| 2 | 60000 | -5.66 | -15.66 |
| 3 | 60001 | -4.70 | -14.70 |
| 4 | 59999 | -8.31 | -18.31 |
| 5 | 60000 | -10.51 | -20.51 |
| 6 | 60000 | -6.72 | -16.72 |
| 7 | 60000 | -2.89 | -12.89 |
| 8 | 60000 | -14.92 | -24.92 |
| 9 | 60000 | -1.13 | -11.13 |
| 10 | 60000 | +24.58 | +14.58 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4996 [+0.4563, +0.5420] | +0.5049 [+0.4701, +0.5397] |
| bbw_hi=True | +0.5244 [+0.4953, +0.5518] | +0.5131 [+0.4835, +0.5407] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5146 [+0.4857, +0.5440] | +0.5042 [+0.4762, +0.5294] |
| candidate=True | +0.5792 [+0.4317, +0.7319] | +0.5635 [+0.4624, +0.6528] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5261 [+0.4926, +0.5592] | +0.5022 [+0.4693, +0.5329] |
| pair=AVAX/USDT | +0.5141 [+0.4758, +0.5518] | +0.5008 [+0.4651, +0.5338] |
| pair=BCH/USDT | +0.5215 [+0.4868, +0.5566] | +0.5130 [+0.4799, +0.5459] |
| pair=DOT/USDT | +0.5125 [+0.4737, +0.5517] | +0.5059 [+0.4738, +0.5386] |
| pair=LINK/USDT | +0.5027 [+0.4635, +0.5439] | +0.4904 [+0.4522, +0.5249] |
| pair=LTC/USDT | +0.4990 [+0.4550, +0.5402] | +0.5071 [+0.4707, +0.5433] |
| pair=NEAR/USDT | +0.5301 [+0.4984, +0.5628] | +0.5141 [+0.4807, +0.5441] |
| pair=SOL/USDT | +0.5236 [+0.4847, +0.5629] | +0.4968 [+0.4596, +0.5296] |
| pair=XRP/USDT | +0.5070 [+0.4671, +0.5507] | +0.5028 [+0.4668, +0.5369] |
| pair=ZEC/USDT | +0.5427 [+0.5129, +0.5725] | +0.5224 [+0.4874, +0.5565] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5164 [+0.4873, +0.5463] | +0.5050 [+0.4767, +0.5314] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5021 [+0.4656, +0.5407] | +0.5011 [+0.4687, +0.5317] |
| volreg_on=True | +0.5272 [+0.4894, +0.5655] | +0.5140 [+0.4752, +0.5510] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| cs_arov/f02 | +0.195350 | False | +0.006458 | unavailable | unavailable |
| cs_arov/f03 | +0.241170 | False | +0.005759 | unavailable | unavailable |
| cs_arov/f04 | +0.280057 | False | +0.006994 | unavailable | unavailable |
| cs_arov/f05 | +0.254211 | False | +0.007149 | unavailable | unavailable |
| cs_arov/f06 | +0.260581 | False | +0.007721 | unavailable | unavailable |
| cs_arov/f07 | +0.300108 | False | +0.007547 | unavailable | unavailable |
| cs_arov/f08 | +0.316649 | False | +0.001287 | unavailable | unavailable |
| cs_arov/f09 | +0.260700 | False | +0.004730 | unavailable | unavailable |
| cs_arov/f10 | +0.242244 | False | +0.001036 | unavailable | unavailable |
| cs_arov/f11 | +0.296808 | False | +0.004416 | unavailable | unavailable |
| cs_arov/f12 | +0.279566 | False | +0.004709 | unavailable | unavailable |
| cs_arov/f13 | +0.239586 | False | -0.001517 | unavailable | unavailable |
| cs_arov/f14 | +0.205770 | False | +0.005599 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha bb02083eb23a91ae; commit 12a1e716; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

