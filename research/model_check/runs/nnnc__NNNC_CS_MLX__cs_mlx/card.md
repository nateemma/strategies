# Model card: nnnc / NNNC_CS_MLX / plan cs_mlx

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | no |
| early_beats_persistence | yes |
| early_ci_above_chance | no |
| late_beats_linear | yes |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: cs_mlx/f02 pass (3465 bars, max diff +0.00000000), cs_mlx/f03 pass (3850 bars, max diff +0.00000000), cs_mlx/f04 pass (3850 bars, max diff +0.00000000), cs_mlx/f05 pass (3850 bars, max diff +0.00000000), cs_mlx/f06 pass (3850 bars, max diff +0.00000000), cs_mlx/f07 pass (3850 bars, max diff +0.00000000), cs_mlx/f08 pass (3850 bars, max diff +0.00000000), cs_mlx/f09 pass (3850 bars, max diff +0.00000000), cs_mlx/f10 pass (3850 bars, max diff +0.00000000), cs_mlx/f11 pass (3850 bars, max diff +0.00000000), cs_mlx/f12 pass (3850 bars, max diff +0.00000000), cs_mlx/f13 pass (3850 bars, max diff +0.00000000), cs_mlx/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['cs_mlx/f02']
- warm-up parity (share of test bars with incomplete causal-input history): cs_mlx/f02 0.000, cs_mlx/f03 0.000, cs_mlx/f04 0.000, cs_mlx/f05 0.000, cs_mlx/f06 0.000, cs_mlx/f07 0.000, cs_mlx/f08 0.000, cs_mlx/f09 0.000, cs_mlx/f10 0.000, cs_mlx/f11 0.000, cs_mlx/f12 0.000, cs_mlx/f13 0.000, cs_mlx/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5197 [+0.4975, +0.5417] | +0.5173 [+0.4943, +0.5393] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5273 [+0.5077, +0.5474] | +0.5163 [+0.4958, +0.5354] |
| tree | +0.5240 [+0.4994, +0.5493] | +0.5086 [+0.4826, +0.5321] |
| null | +0.5020 [+0.4812, +0.5246] | +0.5050 [+0.4824, +0.5273] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0340 [-0.0103, +0.0766] | +0.0360 [-0.0072, +0.0794] |
| model_minus_linear | -0.0076 [-0.0204, +0.0066] | +0.0010 [-0.0150, +0.0177] |
| model_minus_tree | -0.0043 [-0.0267, +0.0183] | +0.0088 [-0.0146, +0.0322] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9673 [+0.9611, +0.9735] | +0.9610 [+0.9560, +0.9660] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9258 [+0.9195, +0.9322] | +0.9260 [+0.9204, +0.9320] |
| tree | +0.9669 [+0.9620, +0.9720] | +0.9604 [+0.9561, +0.9646] |
| null | +0.5025 [+0.4828, +0.5227] | +0.5350 [+0.5177, +0.5537] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6449 [+0.6195, +0.6694] | +0.6768 [+0.6548, +0.6977] |
| model_minus_linear | +0.0414 [+0.0369, +0.0462] | +0.0351 [+0.0309, +0.0392] |
| model_minus_tree | +0.0004 [-0.0019, +0.0026] | +0.0006 [-0.0009, +0.0021] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.648; top-decile net +62.93 [+32.80, +92.52]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +9.23 | -0.77 |
| 2 | 51694 | -2.82 | -12.82 |
| 3 | 51694 | -9.44 | -19.44 |
| 4 | 51694 | -2.38 | -12.38 |
| 5 | 51694 | +2.12 | -7.88 |
| 6 | 51694 | +4.00 | -6.00 |
| 7 | 51694 | +5.20 | -4.80 |
| 8 | 51694 | +5.69 | -4.31 |
| 9 | 51694 | +13.83 | +3.83 |
| 10 | 51694 | +72.93 | +62.93 |

**late**: monotonicity +0.503; top-decile net +18.96 [-15.32, +52.59]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -14.15 | -24.15 |
| 2 | 60000 | -8.38 | -18.38 |
| 3 | 60000 | -8.09 | -18.09 |
| 4 | 60000 | -6.24 | -16.24 |
| 5 | 60000 | -4.41 | -14.41 |
| 6 | 60000 | -3.00 | -13.00 |
| 7 | 60000 | -6.76 | -16.76 |
| 8 | 60000 | -12.80 | -22.80 |
| 9 | 60000 | -7.08 | -17.08 |
| 10 | 60000 | +28.96 | +18.96 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5031 [+0.4692, +0.5362] | +0.5156 [+0.4789, +0.5537] |
| bbw_hi=True | +0.5281 [+0.5044, +0.5510] | +0.5222 [+0.4981, +0.5455] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5194 [+0.4971, +0.5414] | +0.5172 [+0.4942, +0.5392] |
| candidate=True | +0.6870 [+0.3071, +1.1007] | +0.5689 [+0.3653, +0.7745] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5251 [+0.4973, +0.5517] | +0.5177 [+0.4905, +0.5435] |
| pair=AVAX/USDT | +0.5127 [+0.4841, +0.5411] | +0.5120 [+0.4837, +0.5411] |
| pair=BCH/USDT | +0.5290 [+0.5012, +0.5585] | +0.5227 [+0.4950, +0.5504] |
| pair=DOT/USDT | +0.5112 [+0.4805, +0.5416] | +0.5169 [+0.4901, +0.5449] |
| pair=LINK/USDT | +0.4994 [+0.4671, +0.5309] | +0.5036 [+0.4733, +0.5330] |
| pair=LTC/USDT | +0.5073 [+0.4728, +0.5414] | +0.5163 [+0.4841, +0.5482] |
| pair=NEAR/USDT | +0.5311 [+0.5048, +0.5578] | +0.5321 [+0.5061, +0.5577] |
| pair=SOL/USDT | +0.5134 [+0.4814, +0.5439] | +0.5081 [+0.4783, +0.5380] |
| pair=XRP/USDT | +0.5188 [+0.4871, +0.5519] | +0.5098 [+0.4760, +0.5406] |
| pair=ZEC/USDT | +0.5498 [+0.5273, +0.5736] | +0.5283 [+0.5037, +0.5540] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5197 [+0.4975, +0.5417] | +0.5173 [+0.4943, +0.5393] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5076 [+0.4796, +0.5383] | +0.5217 [+0.4910, +0.5535] |
| volreg_on=True | +0.5300 [+0.4989, +0.5594] | +0.5151 [+0.4844, +0.5458] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| cs_mlx/f02 | +0.194384 | False | +0.006386 | unavailable | unavailable |
| cs_mlx/f03 | +0.251444 | False | +0.005531 | unavailable | unavailable |
| cs_mlx/f04 | +0.290523 | False | +0.006581 | unavailable | unavailable |
| cs_mlx/f05 | +0.264570 | False | +0.006689 | unavailable | unavailable |
| cs_mlx/f06 | +0.273241 | False | +0.007224 | unavailable | unavailable |
| cs_mlx/f07 | +0.310833 | False | +0.007422 | unavailable | unavailable |
| cs_mlx/f08 | +0.328820 | False | +0.001215 | unavailable | unavailable |
| cs_mlx/f09 | +0.271091 | False | +0.004627 | unavailable | unavailable |
| cs_mlx/f10 | +0.255200 | False | +0.001031 | unavailable | unavailable |
| cs_mlx/f11 | +0.307952 | False | +0.004296 | unavailable | unavailable |
| cs_mlx/f12 | +0.289114 | False | +0.004473 | unavailable | unavailable |
| cs_mlx/f13 | +0.248335 | False | -0.001419 | unavailable | unavailable |
| cs_mlx/f14 | +0.212987 | False | +0.005307 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 4c263bb957aab240; commit 3e651245; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

