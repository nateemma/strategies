# Model card: nnnc / NNNC_AT_XLSTM / plan at_xlstm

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
- replay agreement: at_xlstm/f02 pass (3465 bars, max diff +0.00000000), at_xlstm/f04 pass (3850 bars, max diff +0.00000000), at_xlstm/f06 pass (3850 bars, max diff +0.00000000), at_xlstm/f08 pass (3850 bars, max diff +0.00000000), at_xlstm/f11 pass (3850 bars, max diff +0.00000000), at_xlstm/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['at_xlstm/f02']
- warm-up parity (share of test bars with incomplete causal-input history): at_xlstm/f02 0.000, at_xlstm/f04 0.000, at_xlstm/f06 0.000, at_xlstm/f08 0.000, at_xlstm/f11 0.000, at_xlstm/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.4840 [+0.4519, +0.5169] | +0.5021 [+0.4699, +0.5319] |
| persistence | +0.4803 [+0.4445, +0.5151] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5020 [+0.4845, +0.5209] | +0.5042 [+0.4836, +0.5240] |
| tree | +0.5055 [+0.4853, +0.5268] | +0.5101 [+0.4876, +0.5306] |
| null | +0.5004 [+0.4710, +0.5280] | +0.4990 [+0.4681, +0.5311] |
| positive_control | +0.5814 [+0.5734, +0.5897] | +0.5851 [+0.5768, +0.5938] |
| model_minus_persistence | +0.0037 [-0.0384, +0.0474] | +0.0164 [-0.0303, +0.0614] |
| model_minus_linear | -0.0180 [-0.0418, +0.0056] | -0.0021 [-0.0223, +0.0174] |
| model_minus_tree | -0.0215 [-0.0398, -0.0024] | -0.0080 [-0.0250, +0.0086] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5474 [+0.5235, +0.5732] | +0.5524 [+0.5276, +0.5748] |
| persistence | +0.4847 [+0.4605, +0.5093] | +0.4906 [+0.4577, +0.5224] |
| linear | +0.5348 [+0.5207, +0.5501] | +0.5379 [+0.5218, +0.5540] |
| tree | +0.5503 [+0.5350, +0.5666] | +0.5558 [+0.5373, +0.5737] |
| null | +0.5115 [+0.4878, +0.5338] | +0.5114 [+0.4865, +0.5367] |
| positive_control | +0.6885 [+0.6831, +0.6939] | +0.6898 [+0.6845, +0.6956] |
| model_minus_persistence | +0.0628 [+0.0279, +0.0975] | +0.0619 [+0.0221, +0.0999] |
| model_minus_linear | +0.0127 [-0.0069, +0.0325] | +0.0146 [-0.0013, +0.0303] |
| model_minus_tree | -0.0029 [-0.0183, +0.0126] | -0.0034 [-0.0168, +0.0098] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.430; top-decile net +5.96 [-14.81, +26.03]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25774 | +51.62 | +41.62 |
| 2 | 25774 | +10.23 | +0.23 |
| 3 | 25774 | +4.22 | -5.78 |
| 4 | 25774 | -1.73 | -11.73 |
| 5 | 25774 | -6.00 | -16.00 |
| 6 | 25774 | -6.97 | -16.97 |
| 7 | 25774 | -10.63 | -20.63 |
| 8 | 25774 | -9.07 | -19.07 |
| 9 | 25774 | -4.07 | -14.07 |
| 10 | 25774 | +15.96 | +5.96 |

**late**: monotonicity -0.321; top-decile net -14.66 [-45.47, +15.02]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | +21.02 | +11.02 |
| 2 | 25440 | -2.29 | -12.29 |
| 3 | 25440 | -17.32 | -27.32 |
| 4 | 25440 | -9.82 | -19.82 |
| 5 | 25440 | -9.67 | -19.67 |
| 6 | 25440 | -7.96 | -17.96 |
| 7 | 25440 | -14.52 | -24.52 |
| 8 | 25440 | -11.71 | -21.71 |
| 9 | 25440 | -12.75 | -22.75 |
| 10 | 25440 | -4.66 | -14.66 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5066 [+0.4814, +0.5294] | +0.5072 [+0.4807, +0.5332] |
| bbw_hi=True | +0.4726 [+0.4316, +0.5141] | +0.4976 [+0.4600, +0.5324] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.4840 [+0.4519, +0.5169] | +0.5021 [+0.4699, +0.5319] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5004 [+0.4537, +0.5515] | +0.5282 [+0.4806, +0.5730] |
| pair=AVAX/USDT | +0.4736 [+0.4293, +0.5182] | +0.5014 [+0.4592, +0.5412] |
| pair=BCH/USDT | +0.4864 [+0.4444, +0.5314] | +0.5090 [+0.4700, +0.5487] |
| pair=DOT/USDT | +0.4772 [+0.4352, +0.5184] | +0.5016 [+0.4587, +0.5407] |
| pair=LINK/USDT | +0.4679 [+0.4256, +0.5120] | +0.5016 [+0.4534, +0.5458] |
| pair=LTC/USDT | +0.4918 [+0.4508, +0.5343] | +0.5162 [+0.4667, +0.5645] |
| pair=NEAR/USDT | +0.4835 [+0.4320, +0.5337] | +0.5077 [+0.4637, +0.5521] |
| pair=SOL/USDT | +0.4741 [+0.4281, +0.5194] | +0.4866 [+0.4402, +0.5306] |
| pair=XRP/USDT | +0.4890 [+0.4436, +0.5327] | +0.4943 [+0.4480, +0.5390] |
| pair=ZEC/USDT | +0.4946 [+0.4483, +0.5422] | +0.4874 [+0.4338, +0.5405] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.4840 [+0.4519, +0.5169] | +0.5021 [+0.4699, +0.5319] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5041 [+0.4714, +0.5366] | +0.5165 [+0.4870, +0.5446] |
| volreg_on=True | +0.4606 [+0.4070, +0.5141] | +0.4879 [+0.4388, +0.5344] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| at_xlstm/f02 | +0.055459 | False | -0.008727 | unavailable | unavailable |
| at_xlstm/f04 | +0.044221 | False | -0.051876 | unavailable | unavailable |
| at_xlstm/f06 | +0.045293 | False | -0.014030 | unavailable | unavailable |
| at_xlstm/f08 | +0.058015 | False | -0.023202 | unavailable | unavailable |
| at_xlstm/f11 | +0.057653 | False | -0.004035 | unavailable | unavailable |
| at_xlstm/f14 | +0.042831 | False | -0.013777 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 257740, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha aa1ada9c7dca2911; commit ba8fe18b; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

