# Model card: nnnc / NNNC_LS_FMAE / plan ls_fmae_es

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
- replay agreement: ls_fmae_es/f02 pass (3465 bars, max diff +0.00000000), ls_fmae_es/f03 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f04 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f05 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f06 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f07 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f08 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f09 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f10 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f11 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f12 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f13 pass (3850 bars, max diff +0.00000000), ls_fmae_es/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ls_fmae_es/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ls_fmae_es/f02 0.000, ls_fmae_es/f03 0.000, ls_fmae_es/f04 0.000, ls_fmae_es/f05 0.000, ls_fmae_es/f06 0.000, ls_fmae_es/f07 0.000, ls_fmae_es/f08 0.000, ls_fmae_es/f09 0.000, ls_fmae_es/f10 0.000, ls_fmae_es/f11 0.000, ls_fmae_es/f12 0.000, ls_fmae_es/f13 0.000, ls_fmae_es/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5130 [+0.4804, +0.5455] | +0.4945 [+0.4645, +0.5217] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5139 [+0.4943, +0.5348] | +0.4965 [+0.4773, +0.5147] |
| tree | +0.5127 [+0.4866, +0.5408] | +0.5016 [+0.4777, +0.5248] |
| null | +0.5062 [+0.4757, +0.5376] | +0.4971 [+0.4687, +0.5251] |
| positive_control | +0.5951 [+0.5863, +0.6039] | +0.5987 [+0.5908, +0.6069] |
| model_minus_persistence | +0.0272 [-0.0112, +0.0651] | +0.0132 [-0.0244, +0.0504] |
| model_minus_linear | -0.0009 [-0.0240, +0.0221] | -0.0020 [-0.0191, +0.0159] |
| model_minus_tree | +0.0003 [-0.0133, +0.0137] | -0.0071 [-0.0158, +0.0016] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6251 [+0.6018, +0.6484] | +0.5877 [+0.5658, +0.6086] |
| persistence | +0.5262 [+0.5047, +0.5492] | +0.5137 [+0.4904, +0.5361] |
| linear | +0.5705 [+0.5552, +0.5856] | +0.5506 [+0.5359, +0.5656] |
| tree | +0.6056 [+0.5866, +0.6256] | +0.5797 [+0.5624, +0.5969] |
| null | +0.5426 [+0.5189, +0.5661] | +0.5255 [+0.5029, +0.5471] |
| positive_control | +0.7004 [+0.6958, +0.7050] | +0.6983 [+0.6941, +0.7028] |
| model_minus_persistence | +0.0990 [+0.0729, +0.1244] | +0.0740 [+0.0456, +0.1014] |
| model_minus_linear | +0.0547 [+0.0389, +0.0700] | +0.0370 [+0.0243, +0.0500] |
| model_minus_tree | +0.0195 [+0.0097, +0.0289] | +0.0079 [+0.0004, +0.0152] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.842; top-decile net +20.50 [-9.74, +53.28]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -10.46 | -20.46 |
| 2 | 51694 | -1.88 | -11.88 |
| 3 | 51694 | +13.47 | +3.47 |
| 4 | 51694 | +6.97 | -3.03 |
| 5 | 51694 | +3.60 | -6.40 |
| 6 | 51694 | +5.45 | -4.55 |
| 7 | 51694 | +11.61 | +1.61 |
| 8 | 51694 | +14.68 | +4.68 |
| 9 | 51694 | +24.43 | +14.43 |
| 10 | 51694 | +30.50 | +20.50 |

**late**: monotonicity +0.333; top-decile net +10.67 [-22.62, +44.26]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +1.77 | -8.23 |
| 2 | 60000 | -8.15 | -18.15 |
| 3 | 60000 | -12.69 | -22.69 |
| 4 | 60000 | -9.40 | -19.40 |
| 5 | 60000 | -13.30 | -23.30 |
| 6 | 60000 | -13.85 | -23.85 |
| 7 | 60000 | -10.66 | -20.66 |
| 8 | 60000 | -3.31 | -13.30 |
| 9 | 60000 | +6.98 | -3.02 |
| 10 | 60000 | +20.67 | +10.67 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5109 [+0.4782, +0.5450] | +0.4887 [+0.4552, +0.5193] |
| bbw_hi=True | +0.5046 [+0.4693, +0.5383] | +0.4999 [+0.4699, +0.5276] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5130 [+0.4804, +0.5455] | +0.4945 [+0.4645, +0.5217] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5258 [+0.4828, +0.5714] | +0.4993 [+0.4631, +0.5369] |
| pair=AVAX/USDT | +0.5320 [+0.4866, +0.5778] | +0.4833 [+0.4420, +0.5230] |
| pair=BCH/USDT | +0.4991 [+0.4593, +0.5419] | +0.4994 [+0.4598, +0.5367] |
| pair=DOT/USDT | +0.5164 [+0.4655, +0.5661] | +0.4913 [+0.4542, +0.5284] |
| pair=LINK/USDT | +0.5118 [+0.4653, +0.5578] | +0.4863 [+0.4405, +0.5272] |
| pair=LTC/USDT | +0.4985 [+0.4529, +0.5456] | +0.4960 [+0.4508, +0.5396] |
| pair=NEAR/USDT | +0.5218 [+0.4747, +0.5656] | +0.5001 [+0.4615, +0.5353] |
| pair=SOL/USDT | +0.5281 [+0.4826, +0.5752] | +0.4917 [+0.4480, +0.5322] |
| pair=XRP/USDT | +0.5305 [+0.4835, +0.5795] | +0.4986 [+0.4531, +0.5411] |
| pair=ZEC/USDT | +0.4893 [+0.4531, +0.5266] | +0.4998 [+0.4640, +0.5358] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5130 [+0.4804, +0.5455] | +0.4945 [+0.4645, +0.5217] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5021 [+0.4686, +0.5380] | +0.4928 [+0.4600, +0.5238] |
| volreg_on=True | +0.5120 [+0.4689, +0.5542] | +0.4997 [+0.4612, +0.5377] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ls_fmae_es/f02 | +0.074026 | False | +0.005947 | unavailable | unavailable |
| ls_fmae_es/f03 | +0.089449 | False | +0.018204 | unavailable | unavailable |
| ls_fmae_es/f04 | +0.094171 | False | +0.010209 | unavailable | unavailable |
| ls_fmae_es/f05 | +0.089358 | False | -0.000494 | unavailable | unavailable |
| ls_fmae_es/f06 | +0.085943 | False | +0.017642 | unavailable | unavailable |
| ls_fmae_es/f07 | +0.094036 | False | +0.021435 | unavailable | unavailable |
| ls_fmae_es/f08 | +0.077773 | False | +0.008897 | unavailable | unavailable |
| ls_fmae_es/f09 | +0.077664 | False | +0.007805 | unavailable | unavailable |
| ls_fmae_es/f10 | +0.078739 | False | -0.014604 | unavailable | unavailable |
| ls_fmae_es/f11 | +0.086556 | False | +0.021487 | unavailable | unavailable |
| ls_fmae_es/f12 | +0.077970 | False | +0.014296 | unavailable | unavailable |
| ls_fmae_es/f13 | +0.087637 | False | +0.003605 | unavailable | unavailable |
| ls_fmae_es/f14 | +0.087502 | False | +0.017251 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha ba24c37e4d9c4b0f; commit daf36a9a; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

