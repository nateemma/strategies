# Model card: nnnc / NNNC_LS_MMR / plan ls_mmr_es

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
- replay agreement: ls_mmr_es/f02 pass (3465 bars, max diff +0.00000000), ls_mmr_es/f03 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f04 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f05 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f06 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f07 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f08 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f09 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f10 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f11 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f12 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f13 pass (3850 bars, max diff +0.00000000), ls_mmr_es/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ls_mmr_es/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ls_mmr_es/f02 0.000, ls_mmr_es/f03 0.000, ls_mmr_es/f04 0.000, ls_mmr_es/f05 0.000, ls_mmr_es/f06 0.000, ls_mmr_es/f07 0.000, ls_mmr_es/f08 0.000, ls_mmr_es/f09 0.000, ls_mmr_es/f10 0.000, ls_mmr_es/f11 0.000, ls_mmr_es/f12 0.000, ls_mmr_es/f13 0.000, ls_mmr_es/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5185 [+0.4849, +0.5530] | +0.5025 [+0.4741, +0.5286] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5209 [+0.5025, +0.5398] | +0.5007 [+0.4829, +0.5176] |
| tree | +0.5191 [+0.4942, +0.5459] | +0.5061 [+0.4832, +0.5279] |
| null | +0.5084 [+0.4778, +0.5407] | +0.5027 [+0.4741, +0.5295] |
| positive_control | +0.5960 [+0.5875, +0.6047] | +0.5992 [+0.5915, +0.6074] |
| model_minus_persistence | +0.0327 [-0.0092, +0.0754] | +0.0212 [-0.0197, +0.0620] |
| model_minus_linear | -0.0024 [-0.0271, +0.0221] | +0.0018 [-0.0153, +0.0180] |
| model_minus_tree | -0.0007 [-0.0170, +0.0147] | -0.0036 [-0.0129, +0.0055] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6152 [+0.5935, +0.6382] | +0.5831 [+0.5624, +0.6023] |
| persistence | +0.4946 [+0.4737, +0.5165] | +0.4889 [+0.4651, +0.5116] |
| linear | +0.5668 [+0.5528, +0.5810] | +0.5460 [+0.5321, +0.5593] |
| tree | +0.5955 [+0.5782, +0.6135] | +0.5728 [+0.5556, +0.5889] |
| null | +0.5440 [+0.5202, +0.5682] | +0.5313 [+0.5092, +0.5523] |
| positive_control | +0.7044 [+0.7000, +0.7089] | +0.7020 [+0.6980, +0.7062] |
| model_minus_persistence | +0.1206 [+0.0894, +0.1517] | +0.0942 [+0.0617, +0.1254] |
| model_minus_linear | +0.0484 [+0.0313, +0.0649] | +0.0370 [+0.0251, +0.0490] |
| model_minus_tree | +0.0197 [+0.0084, +0.0300] | +0.0103 [+0.0031, +0.0172] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.964; top-decile net +43.13 [+18.36, +67.93]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -11.25 | -21.25 |
| 2 | 51694 | -2.59 | -12.59 |
| 3 | 51694 | +2.99 | -7.01 |
| 4 | 51694 | +2.35 | -7.65 |
| 5 | 51694 | +2.98 | -7.02 |
| 6 | 51694 | +3.18 | -6.82 |
| 7 | 51694 | +5.16 | -4.84 |
| 8 | 51694 | +11.25 | +1.25 |
| 9 | 51694 | +31.18 | +21.18 |
| 10 | 51694 | +53.13 | +43.13 |

**late**: monotonicity +0.491; top-decile net +15.47 [-13.13, +44.85]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -0.47 | -10.47 |
| 2 | 60000 | -9.60 | -19.60 |
| 3 | 60000 | -13.79 | -23.79 |
| 4 | 60000 | -14.72 | -24.72 |
| 5 | 60000 | -15.02 | -25.02 |
| 6 | 60000 | -12.47 | -22.47 |
| 7 | 60000 | -7.10 | -17.10 |
| 8 | 60000 | -3.56 | -13.56 |
| 9 | 60000 | +9.32 | -0.68 |
| 10 | 60000 | +25.47 | +15.47 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5087 [+0.4745, +0.5443] | +0.4940 [+0.4630, +0.5227] |
| bbw_hi=True | +0.5199 [+0.4829, +0.5572] | +0.5134 [+0.4861, +0.5384] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5185 [+0.4849, +0.5530] | +0.5025 [+0.4741, +0.5286] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5221 [+0.4779, +0.5657] | +0.5084 [+0.4739, +0.5420] |
| pair=AVAX/USDT | +0.5396 [+0.4929, +0.5848] | +0.4912 [+0.4516, +0.5289] |
| pair=BCH/USDT | +0.5119 [+0.4710, +0.5564] | +0.5139 [+0.4739, +0.5508] |
| pair=DOT/USDT | +0.5180 [+0.4689, +0.5670] | +0.5006 [+0.4643, +0.5365] |
| pair=LINK/USDT | +0.5011 [+0.4561, +0.5475] | +0.4815 [+0.4394, +0.5183] |
| pair=LTC/USDT | +0.5063 [+0.4582, +0.5534] | +0.5014 [+0.4569, +0.5450] |
| pair=NEAR/USDT | +0.5279 [+0.4825, +0.5719] | +0.5137 [+0.4795, +0.5458] |
| pair=SOL/USDT | +0.5226 [+0.4778, +0.5695] | +0.4926 [+0.4513, +0.5321] |
| pair=XRP/USDT | +0.5312 [+0.4842, +0.5811] | +0.5036 [+0.4602, +0.5450] |
| pair=ZEC/USDT | +0.5430 [+0.5063, +0.5815] | +0.5279 [+0.4964, +0.5608] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5185 [+0.4849, +0.5530] | +0.5025 [+0.4741, +0.5286] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5006 [+0.4660, +0.5364] | +0.4985 [+0.4661, +0.5276] |
| volreg_on=True | +0.5271 [+0.4825, +0.5719] | +0.5122 [+0.4765, +0.5461] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ls_mmr_es/f02 | +0.081613 | False | +0.008888 | unavailable | unavailable |
| ls_mmr_es/f03 | +0.067745 | False | +0.023660 | unavailable | unavailable |
| ls_mmr_es/f04 | +0.061397 | False | +0.011924 | unavailable | unavailable |
| ls_mmr_es/f05 | +0.067644 | False | +0.010974 | unavailable | unavailable |
| ls_mmr_es/f06 | +0.062135 | False | +0.032666 | unavailable | unavailable |
| ls_mmr_es/f07 | +0.065119 | False | +0.038600 | unavailable | unavailable |
| ls_mmr_es/f08 | +0.044561 | False | +0.010698 | unavailable | unavailable |
| ls_mmr_es/f09 | +0.061280 | False | +0.011611 | unavailable | unavailable |
| ls_mmr_es/f10 | +0.071688 | False | -0.006587 | unavailable | unavailable |
| ls_mmr_es/f11 | +0.068343 | False | +0.016629 | unavailable | unavailable |
| ls_mmr_es/f12 | +0.069239 | False | +0.013786 | unavailable | unavailable |
| ls_mmr_es/f13 | +0.074299 | False | +0.005416 | unavailable | unavailable |
| ls_mmr_es/f14 | +0.071069 | False | +0.018050 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 9fbc9a1d0824a0c6; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

