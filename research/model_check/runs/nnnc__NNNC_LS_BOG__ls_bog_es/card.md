# Model card: nnnc / NNNC_LS_BOG / plan ls_bog_es

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: ls_bog_es/f02 pass (3465 bars, max diff +0.00000000), ls_bog_es/f03 pass (3850 bars, max diff +0.00000000), ls_bog_es/f04 pass (3850 bars, max diff +0.00000000), ls_bog_es/f05 pass (3850 bars, max diff +0.00000000), ls_bog_es/f06 pass (3850 bars, max diff +0.00000000), ls_bog_es/f07 pass (3850 bars, max diff +0.00000000), ls_bog_es/f08 pass (3850 bars, max diff +0.00000000), ls_bog_es/f09 pass (3850 bars, max diff +0.00000000), ls_bog_es/f10 pass (3850 bars, max diff +0.00000000), ls_bog_es/f11 pass (3850 bars, max diff +0.00000000), ls_bog_es/f12 pass (3850 bars, max diff +0.00000000), ls_bog_es/f13 pass (3850 bars, max diff +0.00000000), ls_bog_es/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ls_bog_es/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ls_bog_es/f02 0.000, ls_bog_es/f03 0.000, ls_bog_es/f04 0.000, ls_bog_es/f05 0.000, ls_bog_es/f06 0.000, ls_bog_es/f07 0.000, ls_bog_es/f08 0.000, ls_bog_es/f09 0.000, ls_bog_es/f10 0.000, ls_bog_es/f11 0.000, ls_bog_es/f12 0.000, ls_bog_es/f13 0.000, ls_bog_es/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5117 [+0.4841, +0.5403] | +0.4920 [+0.4657, +0.5175] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.4809 [+0.4642, +0.4984] | +0.4823 [+0.4647, +0.4995] |
| tree | +0.4920 [+0.4699, +0.5156] | +0.4912 [+0.4677, +0.5145] |
| null | +0.5025 [+0.4757, +0.5287] | +0.4978 [+0.4733, +0.5239] |
| positive_control | +0.5237 [+0.5169, +0.5306] | +0.5233 [+0.5172, +0.5294] |
| model_minus_persistence | +0.0260 [-0.0129, +0.0652] | +0.0107 [-0.0286, +0.0503] |
| model_minus_linear | +0.0308 [+0.0037, +0.0576] | +0.0097 [-0.0167, +0.0352] |
| model_minus_tree | +0.0197 [-0.0022, +0.0421] | +0.0008 [-0.0146, +0.0164] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9676 [+0.9638, +0.9715] | +0.9651 [+0.9616, +0.9687] |
| persistence | +0.7639 [+0.7405, +0.7868] | +0.7531 [+0.7305, +0.7735] |
| linear | +0.9562 [+0.9515, +0.9608] | +0.9546 [+0.9504, +0.9589] |
| tree | +0.9707 [+0.9667, +0.9747] | +0.9678 [+0.9640, +0.9715] |
| null | +0.5578 [+0.5342, +0.5831] | +0.5698 [+0.5468, +0.5931] |
| positive_control | +0.8489 [+0.8450, +0.8526] | +0.8569 [+0.8532, +0.8601] |
| model_minus_persistence | +0.2037 [+0.1807, +0.2277] | +0.2120 [+0.1911, +0.2348] |
| model_minus_linear | +0.0114 [+0.0096, +0.0132] | +0.0105 [+0.0087, +0.0124] |
| model_minus_tree | -0.0031 [-0.0044, -0.0018] | -0.0027 [-0.0044, -0.0008] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.915; top-decile net -0.08 [-27.01, +26.80]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -6.98 | -16.98 |
| 2 | 51694 | -4.60 | -14.60 |
| 3 | 51694 | -0.12 | -10.12 |
| 4 | 51694 | +3.43 | -6.57 |
| 5 | 51694 | +5.39 | -4.61 |
| 6 | 51694 | +5.58 | -4.42 |
| 7 | 51694 | +24.16 | +14.15 |
| 8 | 51694 | +34.85 | +24.85 |
| 9 | 51694 | +26.75 | +16.75 |
| 10 | 51694 | +9.92 | -0.08 |

**late**: monotonicity -0.091; top-decile net -11.94 [-38.40, +14.35]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -1.64 | -11.64 |
| 2 | 60000 | -2.60 | -12.60 |
| 3 | 60000 | -5.22 | -15.22 |
| 4 | 60000 | -8.70 | -18.70 |
| 5 | 60000 | -7.22 | -17.22 |
| 6 | 60000 | -7.95 | -17.95 |
| 7 | 60000 | -2.80 | -12.80 |
| 8 | 60000 | +8.48 | -1.52 |
| 9 | 60000 | -12.36 | -22.36 |
| 10 | 60000 | -1.94 | -11.94 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5046 [+0.4763, +0.5336] | +0.4925 [+0.4625, +0.5225] |
| bbw_hi=True | +0.4974 [+0.4665, +0.5260] | +0.4855 [+0.4581, +0.5111] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5116 [+0.4849, +0.5395] | +0.4919 [+0.4659, +0.5171] |
| candidate=True | +0.5180 [+0.4827, +0.5550] | +0.4990 [+0.4633, +0.5350] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5099 [+0.4738, +0.5481] | +0.4851 [+0.4538, +0.5156] |
| pair=AVAX/USDT | +0.5214 [+0.4811, +0.5607] | +0.4933 [+0.4564, +0.5277] |
| pair=BCH/USDT | +0.4989 [+0.4641, +0.5362] | +0.4998 [+0.4665, +0.5323] |
| pair=DOT/USDT | +0.5173 [+0.4761, +0.5598] | +0.4902 [+0.4587, +0.5221] |
| pair=LINK/USDT | +0.5135 [+0.4775, +0.5513] | +0.4865 [+0.4495, +0.5196] |
| pair=LTC/USDT | +0.5126 [+0.4747, +0.5496] | +0.4956 [+0.4558, +0.5340] |
| pair=NEAR/USDT | +0.5152 [+0.4741, +0.5547] | +0.4742 [+0.4416, +0.5036] |
| pair=SOL/USDT | +0.5291 [+0.4891, +0.5690] | +0.4963 [+0.4615, +0.5307] |
| pair=XRP/USDT | +0.5282 [+0.4894, +0.5693] | +0.5013 [+0.4644, +0.5371] |
| pair=ZEC/USDT | +0.4877 [+0.4543, +0.5224] | +0.4907 [+0.4588, +0.5252] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5117 [+0.4841, +0.5403] | +0.4920 [+0.4657, +0.5175] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4967 [+0.4698, +0.5240] | +0.4877 [+0.4583, +0.5144] |
| volreg_on=True | +0.5150 [+0.4784, +0.5510] | +0.5021 [+0.4666, +0.5359] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ls_bog_es/f02 | +0.174341 | False | -0.002746 | unavailable | unavailable |
| ls_bog_es/f03 | +0.238150 | False | +0.002950 | unavailable | unavailable |
| ls_bog_es/f04 | +0.260077 | False | +0.002395 | unavailable | unavailable |
| ls_bog_es/f05 | +0.227711 | False | -0.002294 | unavailable | unavailable |
| ls_bog_es/f06 | +0.249260 | False | -0.002254 | unavailable | unavailable |
| ls_bog_es/f07 | +0.280219 | False | +0.003077 | unavailable | unavailable |
| ls_bog_es/f08 | +0.286019 | False | +0.000535 | unavailable | unavailable |
| ls_bog_es/f09 | +0.249493 | False | -0.001000 | unavailable | unavailable |
| ls_bog_es/f10 | +0.234414 | False | -0.004828 | unavailable | unavailable |
| ls_bog_es/f11 | +0.265941 | False | +0.004496 | unavailable | unavailable |
| ls_bog_es/f12 | +0.247951 | False | -0.000544 | unavailable | unavailable |
| ls_bog_es/f13 | +0.214630 | False | -0.003566 | unavailable | unavailable |
| ls_bog_es/f14 | +0.208262 | False | +0.003741 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha b6fa852ebb5124c8; commit 080a8ca8; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

