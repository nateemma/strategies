# Model card: flh / b601072601e2 / plan t038_v1

## Verdict (buy): **MODEL_FAIL**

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
- replay agreement: t038_v1/f02 pass (2880 bars, max diff +0.00000000), t038_v1/f04 pass (2880 bars, max diff +0.00000000), t038_v1/f06 pass (2880 bars, max diff +0.00000000), t038_v1/f08 pass (2880 bars, max diff +0.00000000), t038_v1/f11 pass (2880 bars, max diff +0.00000000), t038_v1/f14 pass (2880 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): none
- warm-up parity (share of test bars with incomplete causal-input history): t038_v1/f02 0.000, t038_v1/f04 0.000, t038_v1/f06 0.000, t038_v1/f08 0.000, t038_v1/f11 0.000, t038_v1/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5087 [+0.4679, +0.5503] | +0.5058 [+0.4707, +0.5432] |
| persistence | +0.4804 [+0.4449, +0.5150] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5333 [+0.5081, +0.5592] | +0.5134 [+0.4823, +0.5448] |
| tree | +0.5248 [+0.4924, +0.5566] | +0.5082 [+0.4696, +0.5499] |
| null | +0.4909 [+0.4522, +0.5301] | +0.5009 [+0.4657, +0.5378] |
| positive_control | +0.5287 [+0.5191, +0.5384] | +0.5332 [+0.5221, +0.5437] |
| model_minus_persistence | +0.0284 [-0.0316, +0.0906] | +0.0201 [-0.0431, +0.0857] |
| model_minus_linear | -0.0246 [-0.0563, +0.0074] | -0.0076 [-0.0373, +0.0245] |
| model_minus_tree | -0.0161 [-0.0337, +0.0012] | -0.0024 [-0.0244, +0.0187] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9702 [+0.9627, +0.9780] | +0.9572 [+0.9481, +0.9665] |
| persistence | +0.3102 [+0.2783, +0.3436] | +0.2926 [+0.2624, +0.3237] |
| linear | +0.9095 [+0.8988, +0.9197] | +0.9166 [+0.9073, +0.9267] |
| tree | +0.9673 [+0.9603, +0.9743] | +0.9555 [+0.9477, +0.9632] |
| null | +0.5512 [+0.5213, +0.5830] | +0.5531 [+0.5282, +0.5791] |
| positive_control | +0.8119 [+0.8072, +0.8164] | +0.7856 [+0.7805, +0.7902] |
| model_minus_persistence | +0.6600 [+0.6233, +0.6941] | +0.6646 [+0.6283, +0.6995] |
| model_minus_linear | +0.0607 [+0.0546, +0.0670] | +0.0405 [+0.0351, +0.0461] |
| model_minus_tree | +0.0029 [+0.0008, +0.0051] | +0.0017 [-0.0015, +0.0048] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.733; top-decile net +51.68 [+11.47, +95.42]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25920 | -4.26 | -14.26 |
| 2 | 25920 | -7.09 | -17.09 |
| 3 | 25920 | -3.88 | -13.88 |
| 4 | 25920 | -1.00 | -11.00 |
| 5 | 25920 | +9.59 | -0.41 |
| 6 | 25920 | -4.41 | -14.40 |
| 7 | 25920 | +0.27 | -9.73 |
| 8 | 25920 | +4.88 | -5.12 |
| 9 | 25920 | +3.56 | -6.44 |
| 10 | 25920 | +61.68 | +51.68 |

**late**: monotonicity +0.370; top-decile net +26.47 [-42.37, +88.22]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | -9.44 | -19.44 |
| 2 | 25440 | -9.19 | -19.18 |
| 3 | 25440 | -10.11 | -20.11 |
| 4 | 25440 | -11.26 | -21.25 |
| 5 | 25440 | -22.66 | -32.66 |
| 6 | 25440 | -26.38 | -36.38 |
| 7 | 25440 | -12.11 | -22.11 |
| 8 | 25440 | -6.06 | -16.06 |
| 9 | 25440 | +1.07 | -8.93 |
| 10 | 25440 | +36.47 | +26.47 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4704 [+0.4115, +0.5325] | +0.5044 [+0.4578, +0.5513] |
| bbw_hi=True | +0.5222 [+0.4809, +0.5641] | +0.5098 [+0.4634, +0.5570] |

- candidate: unavailable
**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5245 [+0.4748, +0.5744] | +0.4901 [+0.4421, +0.5391] |
| pair=AVAX/USDT | +0.4999 [+0.4492, +0.5507] | +0.5037 [+0.4522, +0.5535] |
| pair=BCH/USDT | +0.5098 [+0.4563, +0.5603] | +0.5031 [+0.4557, +0.5520] |
| pair=DOT/USDT | +0.5057 [+0.4497, +0.5622] | +0.5013 [+0.4538, +0.5477] |
| pair=LINK/USDT | +0.5173 [+0.4627, +0.5745] | +0.4914 [+0.4437, +0.5425] |
| pair=LTC/USDT | +0.4918 [+0.4285, +0.5552] | +0.5075 [+0.4528, +0.5612] |
| pair=NEAR/USDT | +0.5101 [+0.4643, +0.5583] | +0.4946 [+0.4441, +0.5472] |
| pair=SOL/USDT | +0.5159 [+0.4577, +0.5726] | +0.5195 [+0.4693, +0.5678] |
| pair=XRP/USDT | +0.4719 [+0.4136, +0.5294] | +0.5163 [+0.4631, +0.5704] |
| pair=ZEC/USDT | +0.5322 [+0.4849, +0.5782] | +0.5271 [+0.4706, +0.5838] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5087 [+0.4679, +0.5503] | +0.5058 [+0.4707, +0.5432] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4874 [+0.4418, +0.5361] | +0.4861 [+0.4493, +0.5243] |
| volreg_on=True | +0.5324 [+0.4779, +0.5875] | +0.5253 [+0.4698, +0.5793] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| t038_v1/f02 | +0.133684 | False | +0.009226 | -0.42376323 | 63 |
| t038_v1/f04 | +0.209086 | False | +0.010068 | -0.26483944 | 87 |
| t038_v1/f06 | +0.181934 | False | +0.015017 | 0.0002369 | 90 |
| t038_v1/f08 | +0.246121 | False | +0.003068 | 0.03748043 | 97 |
| t038_v1/f11 | +0.225935 | False | +0.007685 | 0.16665937 | 86 |
| t038_v1/f14 | +0.147926 | False | +0.008683 | -0.03456234 | 62 |

## Provenance

- judged eras: early, late; bars per era: {'early': 259200, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter flh@1
- plan sha 6770cf96c54af985; commit 9dcd5ade; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

