# Model card: nnnc / NNNC_LB_OPT / plan lb_opt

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
- replay agreement: lb_opt/f02 pass (3465 bars, max diff +0.00000000), lb_opt/f03 pass (3850 bars, max diff +0.00000000), lb_opt/f04 pass (3850 bars, max diff +0.00000000), lb_opt/f05 pass (3850 bars, max diff +0.00000000), lb_opt/f06 pass (3850 bars, max diff +0.00000000), lb_opt/f07 pass (3850 bars, max diff +0.00000000), lb_opt/f08 pass (3850 bars, max diff +0.00000000), lb_opt/f09 pass (3850 bars, max diff +0.00000000), lb_opt/f10 pass (3850 bars, max diff +0.00000000), lb_opt/f11 pass (3850 bars, max diff +0.00000000), lb_opt/f12 pass (3850 bars, max diff +0.00000000), lb_opt/f13 pass (3850 bars, max diff +0.00000000), lb_opt/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['lb_opt/f02']
- warm-up parity (share of test bars with incomplete causal-input history): lb_opt/f02 0.000, lb_opt/f03 0.000, lb_opt/f04 0.000, lb_opt/f05 0.000, lb_opt/f06 0.000, lb_opt/f07 0.000, lb_opt/f08 0.000, lb_opt/f09 0.000, lb_opt/f10 0.000, lb_opt/f11 0.000, lb_opt/f12 0.000, lb_opt/f13 0.000, lb_opt/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5161 [+0.4788, +0.5548] | +0.4984 [+0.4662, +0.5286] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5185 [+0.4990, +0.5393] | +0.4996 [+0.4807, +0.5178] |
| tree | +0.5163 [+0.4898, +0.5456] | +0.5052 [+0.4805, +0.5289] |
| null | +0.5083 [+0.4738, +0.5437] | +0.5010 [+0.4691, +0.5322] |
| positive_control | +0.5976 [+0.5891, +0.6061] | +0.6021 [+0.5941, +0.6106] |
| model_minus_persistence | +0.0304 [-0.0136, +0.0758] | +0.0170 [-0.0277, +0.0601] |
| model_minus_linear | -0.0024 [-0.0282, +0.0228] | -0.0012 [-0.0203, +0.0167] |
| model_minus_tree | -0.0002 [-0.0176, +0.0150] | -0.0068 [-0.0177, +0.0033] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.6285 [+0.6031, +0.6552] | +0.5928 [+0.5680, +0.6149] |
| persistence | +0.4953 [+0.4741, +0.5179] | +0.4901 [+0.4650, +0.5127] |
| linear | +0.5751 [+0.5596, +0.5911] | +0.5522 [+0.5367, +0.5670] |
| tree | +0.6058 [+0.5868, +0.6258] | +0.5828 [+0.5639, +0.6005] |
| null | +0.5537 [+0.5273, +0.5812] | +0.5401 [+0.5146, +0.5647] |
| positive_control | +0.6989 [+0.6944, +0.7035] | +0.6959 [+0.6917, +0.7006] |
| model_minus_persistence | +0.1332 [+0.0999, +0.1662] | +0.1027 [+0.0677, +0.1373] |
| model_minus_linear | +0.0534 [+0.0353, +0.0712] | +0.0406 [+0.0263, +0.0545] |
| model_minus_tree | +0.0227 [+0.0109, +0.0337] | +0.0100 [+0.0011, +0.0181] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.782; top-decile net +48.34 [+16.00, +80.97]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -7.72 | -17.72 |
| 2 | 51694 | -6.85 | -16.85 |
| 3 | 51694 | +4.95 | -5.05 |
| 4 | 51694 | +10.99 | +0.99 |
| 5 | 51694 | +3.30 | -6.70 |
| 6 | 51694 | -3.68 | -13.68 |
| 7 | 51694 | +2.45 | -7.55 |
| 8 | 51694 | +11.61 | +1.60 |
| 9 | 51694 | +24.98 | +14.98 |
| 10 | 51694 | +58.34 | +48.34 |

**late**: monotonicity +0.176; top-decile net +26.09 [-13.35, +66.00]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | -0.28 | -10.28 |
| 2 | 60000 | -3.18 | -13.18 |
| 3 | 60000 | -7.79 | -17.79 |
| 4 | 60000 | -7.67 | -17.67 |
| 5 | 60000 | -15.76 | -25.76 |
| 6 | 60000 | -20.13 | -30.13 |
| 7 | 60000 | -20.85 | -30.85 |
| 8 | 60000 | -7.65 | -17.65 |
| 9 | 60000 | +5.28 | -4.72 |
| 10 | 60000 | +36.09 | +26.09 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5046 [+0.4690, +0.5424] | +0.4901 [+0.4559, +0.5223] |
| bbw_hi=True | +0.5184 [+0.4765, +0.5607] | +0.5090 [+0.4735, +0.5413] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5161 [+0.4788, +0.5548] | +0.4984 [+0.4662, +0.5286] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5152 [+0.4661, +0.5643] | +0.4971 [+0.4560, +0.5356] |
| pair=AVAX/USDT | +0.5411 [+0.4914, +0.5904] | +0.4875 [+0.4430, +0.5298] |
| pair=BCH/USDT | +0.5027 [+0.4591, +0.5514] | +0.5114 [+0.4685, +0.5518] |
| pair=DOT/USDT | +0.5159 [+0.4626, +0.5678] | +0.4978 [+0.4555, +0.5394] |
| pair=LINK/USDT | +0.5016 [+0.4522, +0.5515] | +0.4810 [+0.4334, +0.5236] |
| pair=LTC/USDT | +0.5034 [+0.4550, +0.5527] | +0.4991 [+0.4503, +0.5451] |
| pair=NEAR/USDT | +0.5282 [+0.4777, +0.5788] | +0.5011 [+0.4599, +0.5394] |
| pair=SOL/USDT | +0.5240 [+0.4733, +0.5742] | +0.4941 [+0.4486, +0.5370] |
| pair=XRP/USDT | +0.5279 [+0.4778, +0.5798] | +0.5044 [+0.4570, +0.5477] |
| pair=ZEC/USDT | +0.5350 [+0.4926, +0.5792] | +0.5208 [+0.4800, +0.5624] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5161 [+0.4788, +0.5548] | +0.4984 [+0.4662, +0.5286] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4967 [+0.4605, +0.5367] | +0.4931 [+0.4581, +0.5259] |
| volreg_on=True | +0.5249 [+0.4764, +0.5738] | +0.5107 [+0.4689, +0.5519] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| lb_opt/f02 | +0.081537 | False | +0.008604 | unavailable | unavailable |
| lb_opt/f03 | +0.097260 | False | +0.016683 | unavailable | unavailable |
| lb_opt/f04 | +0.076202 | False | +0.007561 | unavailable | unavailable |
| lb_opt/f05 | +0.080173 | False | +0.007558 | unavailable | unavailable |
| lb_opt/f06 | +0.076484 | False | +0.023849 | unavailable | unavailable |
| lb_opt/f07 | +0.081576 | False | +0.030288 | unavailable | unavailable |
| lb_opt/f08 | +0.056172 | False | +0.003620 | unavailable | unavailable |
| lb_opt/f09 | +0.069987 | False | +0.008151 | unavailable | unavailable |
| lb_opt/f10 | +0.070791 | False | -0.017779 | unavailable | unavailable |
| lb_opt/f11 | +0.074620 | False | +0.020352 | unavailable | unavailable |
| lb_opt/f12 | +0.085061 | False | +0.006901 | unavailable | unavailable |
| lb_opt/f13 | +0.101182 | False | +0.003817 | unavailable | unavailable |
| lb_opt/f14 | +0.095259 | False | +0.014264 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 7f2517b57208fc7f; commit 63e1cf09; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

