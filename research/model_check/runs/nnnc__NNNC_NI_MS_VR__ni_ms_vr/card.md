# Model card: nnnc / NNNC_NI_MS_VR / plan ni_ms_vr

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
- replay agreement: ni_ms_vr/f02 pass (3465 bars, max diff +0.00000000), ni_ms_vr/f03 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f04 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f05 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f06 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f07 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f08 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f09 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f10 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f11 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f12 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f13 pass (3850 bars, max diff +0.00000000), ni_ms_vr/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ni_ms_vr/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ni_ms_vr/f02 0.000, ni_ms_vr/f03 0.000, ni_ms_vr/f04 0.000, ni_ms_vr/f05 0.000, ni_ms_vr/f06 0.000, ni_ms_vr/f07 0.000, ni_ms_vr/f08 0.000, ni_ms_vr/f09 0.000, ni_ms_vr/f10 0.000, ni_ms_vr/f11 0.000, ni_ms_vr/f12 0.000, ni_ms_vr/f13 0.000, ni_ms_vr/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5148 [+0.4847, +0.5460] | +0.4988 [+0.4677, +0.5287] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5279 [+0.5080, +0.5482] | +0.5169 [+0.4959, +0.5365] |
| tree | +0.5202 [+0.4943, +0.5468] | +0.5072 [+0.4805, +0.5317] |
| null | +0.4969 [+0.4663, +0.5300] | +0.4945 [+0.4653, +0.5230] |
| positive_control | +0.5302 [+0.5230, +0.5373] | +0.5301 [+0.5237, +0.5364] |
| model_minus_persistence | +0.0291 [-0.0168, +0.0725] | +0.0175 [-0.0309, +0.0639] |
| model_minus_linear | -0.0130 [-0.0356, +0.0119] | -0.0180 [-0.0399, +0.0037] |
| model_minus_tree | -0.0053 [-0.0326, +0.0233] | -0.0083 [-0.0236, +0.0068] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9677 [+0.9613, +0.9739] | +0.9608 [+0.9554, +0.9662] |
| persistence | +0.3224 [+0.2995, +0.3464] | +0.2842 [+0.2652, +0.3036] |
| linear | +0.9264 [+0.9195, +0.9332] | +0.9258 [+0.9198, +0.9322] |
| tree | +0.9669 [+0.9611, +0.9727] | +0.9600 [+0.9550, +0.9650] |
| null | +0.5190 [+0.4945, +0.5443] | +0.5928 [+0.5748, +0.6108] |
| positive_control | +0.7987 [+0.7953, +0.8020] | +0.8025 [+0.7992, +0.8058] |
| model_minus_persistence | +0.6453 [+0.6195, +0.6699] | +0.6766 [+0.6545, +0.6977] |
| model_minus_linear | +0.0413 [+0.0373, +0.0457] | +0.0351 [+0.0309, +0.0391] |
| model_minus_tree | +0.0008 [-0.0019, +0.0035] | +0.0009 [-0.0012, +0.0029] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.952; top-decile net +64.01 [+34.16, +92.43]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -4.16 | -14.16 |
| 2 | 51694 | -2.17 | -12.17 |
| 3 | 51694 | -1.07 | -11.07 |
| 4 | 51694 | -1.57 | -11.57 |
| 5 | 51694 | +1.07 | -8.93 |
| 6 | 51694 | +5.88 | -4.12 |
| 7 | 51694 | +10.76 | +0.76 |
| 8 | 51694 | +4.83 | -5.17 |
| 9 | 51694 | +10.79 | +0.79 |
| 10 | 51694 | +74.01 | +64.01 |

**late**: monotonicity +0.067; top-decile net +16.82 [-17.87, +50.17]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -6.26 | -16.26 |
| 2 | 60000 | -1.20 | -11.20 |
| 3 | 60000 | -2.53 | -12.53 |
| 4 | 60001 | -11.52 | -21.52 |
| 5 | 59999 | -14.81 | -24.81 |
| 6 | 60000 | -10.38 | -20.38 |
| 7 | 60000 | -2.21 | -12.21 |
| 8 | 60000 | -16.75 | -26.75 |
| 9 | 60000 | -3.12 | -13.12 |
| 10 | 60000 | +26.82 | +16.82 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4959 [+0.4509, +0.5413] | +0.4864 [+0.4435, +0.5309] |
| bbw_hi=True | +0.5229 [+0.4937, +0.5522] | +0.5133 [+0.4837, +0.5403] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5148 [+0.4847, +0.5460] | +0.4988 [+0.4677, +0.5287] |
| candidate=True | +0.7143 [-0.8302, +2.0000] | +0.5547 [+0.3307, +0.8129] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5247 [+0.4885, +0.5602] | +0.4994 [+0.4651, +0.5337] |
| pair=AVAX/USDT | +0.5158 [+0.4762, +0.5555] | +0.4941 [+0.4556, +0.5308] |
| pair=BCH/USDT | +0.5160 [+0.4805, +0.5528] | +0.5071 [+0.4689, +0.5432] |
| pair=DOT/USDT | +0.5129 [+0.4731, +0.5559] | +0.4990 [+0.4657, +0.5327] |
| pair=LINK/USDT | +0.5058 [+0.4649, +0.5498] | +0.4836 [+0.4435, +0.5216] |
| pair=LTC/USDT | +0.4919 [+0.4464, +0.5358] | +0.5026 [+0.4620, +0.5410] |
| pair=NEAR/USDT | +0.5291 [+0.4958, +0.5641] | +0.5073 [+0.4741, +0.5389] |
| pair=SOL/USDT | +0.5261 [+0.4838, +0.5690] | +0.4845 [+0.4455, +0.5222] |
| pair=XRP/USDT | +0.5048 [+0.4622, +0.5525] | +0.4989 [+0.4574, +0.5374] |
| pair=ZEC/USDT | +0.5388 [+0.5075, +0.5701] | +0.5185 [+0.4841, +0.5544] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5148 [+0.4847, +0.5460] | +0.4988 [+0.4677, +0.5287] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4961 [+0.4579, +0.5355] | +0.4895 [+0.4531, +0.5245] |
| volreg_on=True | +0.5293 [+0.4905, +0.5686] | +0.5148 [+0.4755, +0.5527] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ni_ms_vr/f02 | +0.196312 | False | +0.006286 | unavailable | unavailable |
| ni_ms_vr/f03 | +0.251468 | False | +0.005524 | unavailable | unavailable |
| ni_ms_vr/f04 | +0.289200 | False | +0.006800 | unavailable | unavailable |
| ni_ms_vr/f05 | +0.266350 | False | +0.006737 | unavailable | unavailable |
| ni_ms_vr/f06 | +0.272055 | False | +0.007397 | unavailable | unavailable |
| ni_ms_vr/f07 | +0.310264 | False | +0.007327 | unavailable | unavailable |
| ni_ms_vr/f08 | +0.327483 | False | +0.001221 | unavailable | unavailable |
| ni_ms_vr/f09 | +0.267763 | False | +0.004601 | unavailable | unavailable |
| ni_ms_vr/f10 | +0.254340 | False | +0.001015 | unavailable | unavailable |
| ni_ms_vr/f11 | +0.305471 | False | +0.004183 | unavailable | unavailable |
| ni_ms_vr/f12 | +0.286593 | False | +0.004596 | unavailable | unavailable |
| ni_ms_vr/f13 | +0.248840 | False | -0.001481 | unavailable | unavailable |
| ni_ms_vr/f14 | +0.213064 | False | +0.005398 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha ea9ff2b163008e4f; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

