# Model card: nnnc / NNNC_NI_GBR_MS_BV / plan ni_gbr_ms_bv

## Verdict (trading): **MODEL_FAIL**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_beats_linear | yes |
| early_beats_persistence | yes |
| early_ci_above_chance | yes |
| late_beats_linear | no |
| late_beats_persistence | yes |
| late_ci_above_chance | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': True, 'late': True}
- positive control above chance: {'early': True, 'late': True}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: ni_gbr_ms_bv/f02 pass (3465 bars, max diff +0.00000000), ni_gbr_ms_bv/f03 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f04 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f05 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f06 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f07 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f08 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f09 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f10 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f11 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f12 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f13 pass (3850 bars, max diff +0.00000000), ni_gbr_ms_bv/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ni_gbr_ms_bv/f02', 'ni_gbr_ms_bv/f03', 'ni_gbr_ms_bv/f04', 'ni_gbr_ms_bv/f05', 'ni_gbr_ms_bv/f06', 'ni_gbr_ms_bv/f07', 'ni_gbr_ms_bv/f08', 'ni_gbr_ms_bv/f09', 'ni_gbr_ms_bv/f10', 'ni_gbr_ms_bv/f11', 'ni_gbr_ms_bv/f12', 'ni_gbr_ms_bv/f13', 'ni_gbr_ms_bv/f14']
- warm-up parity (share of test bars with incomplete causal-input history): ni_gbr_ms_bv/f02 0.000, ni_gbr_ms_bv/f03 0.000, ni_gbr_ms_bv/f04 0.000, ni_gbr_ms_bv/f05 0.000, ni_gbr_ms_bv/f06 0.000, ni_gbr_ms_bv/f07 0.000, ni_gbr_ms_bv/f08 0.000, ni_gbr_ms_bv/f09 0.000, ni_gbr_ms_bv/f10 0.000, ni_gbr_ms_bv/f11 0.000, ni_gbr_ms_bv/f12 0.000, ni_gbr_ms_bv/f13 0.000, ni_gbr_ms_bv/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5240 [+0.5020, +0.5463] | +0.5082 [+0.4817, +0.5331] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5191 [+0.4931, +0.5485] | +0.5130 [+0.4849, +0.5403] |
| tree | +0.5201 [+0.4900, +0.5546] | +0.5102 [+0.4794, +0.5410] |
| null | +0.5046 [+0.4841, +0.5268] | +0.4992 [+0.4739, +0.5239] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0382 [-0.0049, +0.0795] | +0.0269 [-0.0180, +0.0724] |
| model_minus_linear | +0.0049 [-0.0191, +0.0273] | -0.0047 [-0.0317, +0.0228] |
| model_minus_tree | +0.0039 [-0.0209, +0.0268] | -0.0019 [-0.0292, +0.0246] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9617 [+0.9560, +0.9673] | +0.9562 [+0.9515, +0.9610] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.7036 [+0.6859, +0.7206] | +0.7011 [+0.6856, +0.7173] |
| tree | +0.7512 [+0.7331, +0.7679] | +0.7376 [+0.7211, +0.7544] |
| null | +0.5379 [+0.5192, +0.5574] | +0.5735 [+0.5558, +0.5912] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6393 [+0.6133, +0.6644] | +0.6720 [+0.6494, +0.6939] |
| model_minus_linear | +0.2580 [+0.2443, +0.2726] | +0.2550 [+0.2418, +0.2677] |
| model_minus_tree | +0.2105 [+0.1978, +0.2245] | +0.2185 [+0.2055, +0.2322] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.855; top-decile net +60.67 [+30.01, +90.22]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +5.42 | -4.58 |
| 2 | 51694 | -5.14 | -15.14 |
| 3 | 51694 | -5.57 | -15.56 |
| 4 | 51694 | -1.21 | -11.21 |
| 5 | 51694 | +0.80 | -9.20 |
| 6 | 51694 | +6.29 | -3.71 |
| 7 | 51694 | +6.13 | -3.87 |
| 8 | 51694 | +6.32 | -3.68 |
| 9 | 51694 | +14.64 | +4.64 |
| 10 | 51694 | +70.67 | +60.67 |

**late**: monotonicity +0.333; top-decile net +13.96 [-19.88, +46.56]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -15.54 | -25.54 |
| 2 | 60000 | -8.08 | -18.08 |
| 3 | 60000 | -4.44 | -14.44 |
| 4 | 60000 | -4.79 | -14.79 |
| 5 | 60000 | -4.88 | -14.88 |
| 6 | 60000 | -6.67 | -16.67 |
| 7 | 60000 | -5.81 | -15.81 |
| 8 | 60000 | -10.68 | -20.68 |
| 9 | 60000 | -5.02 | -15.02 |
| 10 | 60000 | +23.96 | +13.96 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5124 [+0.4865, +0.5391] | +0.4994 [+0.4638, +0.5362] |
| bbw_hi=True | +0.5294 [+0.5016, +0.5552] | +0.5178 [+0.4897, +0.5430] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5240 [+0.5020, +0.5463] | +0.5082 [+0.4815, +0.5331] |
| candidate=True | +0.7454 [+0.2500, +1.4122] | +0.6096 [+0.3778, +0.8387] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5265 [+0.4976, +0.5561] | +0.5134 [+0.4843, +0.5405] |
| pair=AVAX/USDT | +0.5217 [+0.4932, +0.5493] | +0.5019 [+0.4705, +0.5324] |
| pair=BCH/USDT | +0.5339 [+0.5048, +0.5658] | +0.5197 [+0.4876, +0.5509] |
| pair=DOT/USDT | +0.5155 [+0.4846, +0.5450] | +0.5104 [+0.4805, +0.5405] |
| pair=LINK/USDT | +0.5039 [+0.4736, +0.5320] | +0.4928 [+0.4589, +0.5240] |
| pair=LTC/USDT | +0.5252 [+0.4948, +0.5561] | +0.5093 [+0.4752, +0.5437] |
| pair=NEAR/USDT | +0.5303 [+0.5014, +0.5598] | +0.5194 [+0.4898, +0.5480] |
| pair=SOL/USDT | +0.5212 [+0.4910, +0.5499] | +0.4920 [+0.4586, +0.5229] |
| pair=XRP/USDT | +0.5304 [+0.4998, +0.5602] | +0.5032 [+0.4688, +0.5361] |
| pair=ZEC/USDT | +0.5488 [+0.5242, +0.5756] | +0.5211 [+0.4925, +0.5492] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5240 [+0.5020, +0.5463] | +0.5082 [+0.4817, +0.5331] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5090 [+0.4851, +0.5335] | +0.5079 [+0.4781, +0.5386] |
| volreg_on=True | +0.5362 [+0.5017, +0.5681] | +0.5127 [+0.4763, +0.5474] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ni_gbr_ms_bv/f02 | +0.195983 | False | +0.006537 | unavailable | unavailable |
| ni_gbr_ms_bv/f03 | +0.248236 | False | +0.005596 | unavailable | unavailable |
| ni_gbr_ms_bv/f04 | +0.282480 | False | +0.006610 | unavailable | unavailable |
| ni_gbr_ms_bv/f05 | +0.254354 | False | +0.006772 | unavailable | unavailable |
| ni_gbr_ms_bv/f06 | +0.266356 | False | +0.007797 | unavailable | unavailable |
| ni_gbr_ms_bv/f07 | +0.297662 | False | +0.007879 | unavailable | unavailable |
| ni_gbr_ms_bv/f08 | +0.309941 | False | +0.000343 | unavailable | unavailable |
| ni_gbr_ms_bv/f09 | +0.267504 | False | +0.003946 | unavailable | unavailable |
| ni_gbr_ms_bv/f10 | +0.250291 | False | +0.000851 | unavailable | unavailable |
| ni_gbr_ms_bv/f11 | +0.298112 | False | +0.003979 | unavailable | unavailable |
| ni_gbr_ms_bv/f12 | +0.277196 | False | +0.004393 | unavailable | unavailable |
| ni_gbr_ms_bv/f13 | +0.243953 | False | -0.000969 | unavailable | unavailable |
| ni_gbr_ms_bv/f14 | +0.212752 | False | +0.005934 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 80065bad25f0fda5; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

