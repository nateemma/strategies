# Model card: nnnc / NNNC_LB_FSH / plan lb_fsh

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
- replay agreement: lb_fsh/f02 pass (3465 bars, max diff +0.00000000), lb_fsh/f03 pass (3850 bars, max diff +0.00000000), lb_fsh/f04 pass (3850 bars, max diff +0.00000000), lb_fsh/f05 pass (3850 bars, max diff +0.00000000), lb_fsh/f06 pass (3850 bars, max diff +0.00000000), lb_fsh/f07 pass (3850 bars, max diff +0.00000000), lb_fsh/f08 pass (3850 bars, max diff +0.00000000), lb_fsh/f09 pass (3850 bars, max diff +0.00000000), lb_fsh/f10 pass (3850 bars, max diff +0.00000000), lb_fsh/f11 pass (3850 bars, max diff +0.00000000), lb_fsh/f12 pass (3850 bars, max diff +0.00000000), lb_fsh/f13 pass (3850 bars, max diff +0.00000000), lb_fsh/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['lb_fsh/f02']
- warm-up parity (share of test bars with incomplete causal-input history): lb_fsh/f02 0.000, lb_fsh/f03 0.000, lb_fsh/f04 0.000, lb_fsh/f05 0.000, lb_fsh/f06 0.000, lb_fsh/f07 0.000, lb_fsh/f08 0.000, lb_fsh/f09 0.000, lb_fsh/f10 0.000, lb_fsh/f11 0.000, lb_fsh/f12 0.000, lb_fsh/f13 0.000, lb_fsh/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5165 [+0.4989, +0.5330] | +0.5024 [+0.4878, +0.5174] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5192 [+0.5011, +0.5380] | +0.5018 [+0.4853, +0.5183] |
| tree | +0.5133 [+0.4971, +0.5296] | +0.5027 [+0.4868, +0.5176] |
| null | +0.5024 [+0.4867, +0.5187] | +0.4978 [+0.4814, +0.5142] |
| positive_control | +0.5673 [+0.5598, +0.5744] | +0.5716 [+0.5651, +0.5784] |
| model_minus_persistence | +0.0307 [-0.0038, +0.0641] | +0.0210 [-0.0125, +0.0563] |
| model_minus_linear | -0.0027 [-0.0138, +0.0092] | +0.0006 [-0.0092, +0.0100] |
| model_minus_tree | +0.0031 [-0.0070, +0.0134] | -0.0003 [-0.0090, +0.0088] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.8102 [+0.7983, +0.8226] | +0.7717 [+0.7600, +0.7824] |
| persistence | +0.4692 [+0.4448, +0.4947] | +0.4734 [+0.4469, +0.4988] |
| linear | +0.7406 [+0.7308, +0.7502] | +0.7224 [+0.7133, +0.7311] |
| tree | +0.8006 [+0.7904, +0.8109] | +0.7659 [+0.7550, +0.7757] |
| null | +0.5095 [+0.4966, +0.5223] | +0.5248 [+0.5124, +0.5374] |
| positive_control | +0.7363 [+0.7328, +0.7398] | +0.7308 [+0.7278, +0.7340] |
| model_minus_persistence | +0.3410 [+0.3114, +0.3709] | +0.2983 [+0.2684, +0.3294] |
| model_minus_linear | +0.0696 [+0.0574, +0.0821] | +0.0493 [+0.0362, +0.0611] |
| model_minus_tree | +0.0097 [+0.0051, +0.0138] | +0.0058 [+0.0019, +0.0097] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.733; top-decile net +40.31 [+11.80, +66.30]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +8.38 | -1.62 |
| 2 | 51694 | +1.48 | -8.52 |
| 3 | 51694 | -1.25 | -11.25 |
| 4 | 51694 | +2.80 | -7.20 |
| 5 | 51694 | -7.77 | -17.77 |
| 6 | 51694 | +4.73 | -5.27 |
| 7 | 51694 | +9.17 | -0.83 |
| 8 | 51694 | +13.62 | +3.62 |
| 9 | 51694 | +16.89 | +6.89 |
| 10 | 51694 | +50.31 | +40.31 |

**late**: monotonicity -0.042; top-decile net +11.62 [-20.07, +42.39]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +0.03 | -9.97 |
| 2 | 60000 | -3.70 | -13.70 |
| 3 | 60000 | -5.11 | -15.11 |
| 4 | 60000 | -2.46 | -12.46 |
| 5 | 60000 | -6.66 | -16.66 |
| 6 | 60000 | -14.50 | -24.50 |
| 7 | 60000 | -16.88 | -26.88 |
| 8 | 60000 | -11.86 | -21.86 |
| 9 | 60000 | -2.42 | -12.42 |
| 10 | 60000 | +21.62 | +11.62 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5102 [+0.4930, +0.5280] | +0.5065 [+0.4914, +0.5221] |
| bbw_hi=True | +0.5149 [+0.4951, +0.5348] | +0.5032 [+0.4850, +0.5210] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5165 [+0.4989, +0.5330] | +0.5024 [+0.4878, +0.5174] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5262 [+0.4932, +0.5581] | +0.5150 [+0.4867, +0.5425] |
| pair=AVAX/USDT | +0.5181 [+0.4868, +0.5515] | +0.5027 [+0.4761, +0.5295] |
| pair=BCH/USDT | +0.5034 [+0.4738, +0.5349] | +0.5012 [+0.4724, +0.5303] |
| pair=DOT/USDT | +0.5156 [+0.4835, +0.5461] | +0.5022 [+0.4741, +0.5300] |
| pair=LINK/USDT | +0.5233 [+0.4922, +0.5550] | +0.5040 [+0.4767, +0.5328] |
| pair=LTC/USDT | +0.5155 [+0.4813, +0.5488] | +0.4941 [+0.4628, +0.5250] |
| pair=NEAR/USDT | +0.5104 [+0.4808, +0.5395] | +0.5069 [+0.4780, +0.5352] |
| pair=SOL/USDT | +0.5248 [+0.4932, +0.5561] | +0.5035 [+0.4739, +0.5309] |
| pair=XRP/USDT | +0.5160 [+0.4821, +0.5502] | +0.5025 [+0.4733, +0.5331] |
| pair=ZEC/USDT | +0.5251 [+0.4930, +0.5568] | +0.5053 [+0.4748, +0.5358] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5165 [+0.4989, +0.5330] | +0.5024 [+0.4878, +0.5174] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5097 [+0.4903, +0.5298] | +0.5004 [+0.4834, +0.5171] |
| volreg_on=True | +0.5205 [+0.4950, +0.5460] | +0.5062 [+0.4824, +0.5296] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| lb_fsh/f02 | +0.176084 | False | +0.001945 | unavailable | unavailable |
| lb_fsh/f03 | +0.193857 | False | +0.005013 | unavailable | unavailable |
| lb_fsh/f04 | +0.209343 | False | +0.008048 | unavailable | unavailable |
| lb_fsh/f05 | +0.199357 | False | -0.000787 | unavailable | unavailable |
| lb_fsh/f06 | +0.196535 | False | +0.003542 | unavailable | unavailable |
| lb_fsh/f07 | +0.202899 | False | +0.006176 | unavailable | unavailable |
| lb_fsh/f08 | +0.214456 | False | -0.005598 | unavailable | unavailable |
| lb_fsh/f09 | +0.199394 | False | +0.004773 | unavailable | unavailable |
| lb_fsh/f10 | +0.199606 | False | -0.000308 | unavailable | unavailable |
| lb_fsh/f11 | +0.204178 | False | -0.000754 | unavailable | unavailable |
| lb_fsh/f12 | +0.197739 | False | +0.004304 | unavailable | unavailable |
| lb_fsh/f13 | +0.186234 | False | -0.004796 | unavailable | unavailable |
| lb_fsh/f14 | +0.181107 | False | +0.003793 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 418edba398f43f3a; commit 63e1cf09; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

