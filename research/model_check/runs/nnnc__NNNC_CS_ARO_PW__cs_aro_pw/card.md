# Model card: nnnc / NNNC_CS_ARO_PW / plan cs_aro_pw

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
- replay agreement: cs_aro_pw/f02 pass (3465 bars, max diff +0.00000000), cs_aro_pw/f03 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f04 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f05 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f06 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f07 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f08 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f09 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f10 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f11 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f12 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f13 pass (3850 bars, max diff +0.00000000), cs_aro_pw/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['cs_aro_pw/f02']
- warm-up parity (share of test bars with incomplete causal-input history): cs_aro_pw/f02 0.000, cs_aro_pw/f03 0.000, cs_aro_pw/f04 0.000, cs_aro_pw/f05 0.000, cs_aro_pw/f06 0.000, cs_aro_pw/f07 0.000, cs_aro_pw/f08 0.000, cs_aro_pw/f09 0.000, cs_aro_pw/f10 0.000, cs_aro_pw/f11 0.000, cs_aro_pw/f12 0.000, cs_aro_pw/f13 0.000, cs_aro_pw/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5169 [+0.4879, +0.5488] | +0.5084 [+0.4767, +0.5364] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5273 [+0.5077, +0.5474] | +0.5163 [+0.4958, +0.5354] |
| tree | +0.5240 [+0.4994, +0.5493] | +0.5086 [+0.4826, +0.5321] |
| null | +0.4972 [+0.4681, +0.5271] | +0.5019 [+0.4724, +0.5298] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0311 [-0.0135, +0.0742] | +0.0271 [-0.0193, +0.0721] |
| model_minus_linear | -0.0104 [-0.0323, +0.0137] | -0.0080 [-0.0318, +0.0153] |
| model_minus_tree | -0.0071 [-0.0319, +0.0196] | -0.0002 [-0.0158, +0.0154] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9680 [+0.9616, +0.9743] | +0.9607 [+0.9558, +0.9655] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9258 [+0.9195, +0.9322] | +0.9260 [+0.9204, +0.9320] |
| tree | +0.9669 [+0.9620, +0.9720] | +0.9604 [+0.9561, +0.9646] |
| null | +0.5191 [+0.4976, +0.5420] | +0.5925 [+0.5729, +0.6118] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6456 [+0.6199, +0.6703] | +0.6764 [+0.6543, +0.6972] |
| model_minus_linear | +0.0422 [+0.0380, +0.0467] | +0.0347 [+0.0307, +0.0384] |
| model_minus_tree | +0.0011 [-0.0009, +0.0030] | +0.0002 [-0.0012, +0.0016] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.903; top-decile net +62.87 [+33.18, +91.98]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -4.87 | -14.87 |
| 2 | 51695 | -3.67 | -13.66 |
| 3 | 51693 | +2.38 | -7.62 |
| 4 | 51694 | +1.52 | -8.48 |
| 5 | 51694 | +1.46 | -8.54 |
| 6 | 51694 | +7.65 | -2.35 |
| 7 | 51694 | +5.01 | -4.99 |
| 8 | 51694 | +3.76 | -6.24 |
| 9 | 51694 | +12.25 | +2.25 |
| 10 | 51694 | +72.87 | +62.87 |

**late**: monotonicity +0.358; top-decile net +17.98 [-16.25, +50.89]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -10.93 | -20.93 |
| 2 | 60001 | -6.53 | -16.53 |
| 3 | 60000 | -4.97 | -14.97 |
| 4 | 60000 | -5.78 | -15.78 |
| 5 | 59999 | -7.07 | -17.07 |
| 6 | 60000 | -10.62 | -20.62 |
| 7 | 60000 | -2.75 | -12.75 |
| 8 | 60000 | -16.16 | -26.16 |
| 9 | 60000 | -5.09 | -15.10 |
| 10 | 60000 | +27.98 | +17.98 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5015 [+0.4607, +0.5444] | +0.5117 [+0.4687, +0.5528] |
| bbw_hi=True | +0.5243 [+0.4952, +0.5528] | +0.5144 [+0.4847, +0.5419] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5153 [+0.4868, +0.5461] | +0.5076 [+0.4767, +0.5352] |
| candidate=True | +0.6108 [+0.3903, +0.8315] | +0.5742 [+0.4697, +0.6737] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5252 [+0.4893, +0.5611] | +0.5032 [+0.4696, +0.5358] |
| pair=AVAX/USDT | +0.5162 [+0.4795, +0.5550] | +0.5091 [+0.4693, +0.5449] |
| pair=BCH/USDT | +0.5179 [+0.4814, +0.5555] | +0.5185 [+0.4821, +0.5531] |
| pair=DOT/USDT | +0.5170 [+0.4794, +0.5571] | +0.5092 [+0.4752, +0.5433] |
| pair=LINK/USDT | +0.5076 [+0.4690, +0.5490] | +0.4920 [+0.4518, +0.5288] |
| pair=LTC/USDT | +0.4986 [+0.4566, +0.5416] | +0.5128 [+0.4709, +0.5521] |
| pair=NEAR/USDT | +0.5266 [+0.4938, +0.5591] | +0.5140 [+0.4817, +0.5452] |
| pair=SOL/USDT | +0.5273 [+0.4893, +0.5661] | +0.5048 [+0.4645, +0.5408] |
| pair=XRP/USDT | +0.5094 [+0.4667, +0.5530] | +0.5110 [+0.4704, +0.5490] |
| pair=ZEC/USDT | +0.5412 [+0.5110, +0.5732] | +0.5201 [+0.4850, +0.5550] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5169 [+0.4879, +0.5488] | +0.5084 [+0.4767, +0.5364] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5012 [+0.4636, +0.5392] | +0.5055 [+0.4677, +0.5418] |
| volreg_on=True | +0.5288 [+0.4926, +0.5661] | +0.5163 [+0.4774, +0.5543] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| cs_aro_pw/f02 | +0.196029 | False | +0.006395 | unavailable | unavailable |
| cs_aro_pw/f03 | +0.252811 | False | +0.005468 | unavailable | unavailable |
| cs_aro_pw/f04 | +0.291895 | False | +0.006657 | unavailable | unavailable |
| cs_aro_pw/f05 | +0.264697 | False | +0.006782 | unavailable | unavailable |
| cs_aro_pw/f06 | +0.271951 | False | +0.007371 | unavailable | unavailable |
| cs_aro_pw/f07 | +0.312275 | False | +0.007272 | unavailable | unavailable |
| cs_aro_pw/f08 | +0.324940 | False | +0.001189 | unavailable | unavailable |
| cs_aro_pw/f09 | +0.269608 | False | +0.004614 | unavailable | unavailable |
| cs_aro_pw/f10 | +0.255087 | False | +0.001027 | unavailable | unavailable |
| cs_aro_pw/f11 | +0.307815 | False | +0.004230 | unavailable | unavailable |
| cs_aro_pw/f12 | +0.288796 | False | +0.004577 | unavailable | unavailable |
| cs_aro_pw/f13 | +0.246431 | False | -0.001464 | unavailable | unavailable |
| cs_aro_pw/f14 | +0.215728 | False | +0.005254 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 46a94cc14d6805b6; commit 12a1e716; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

