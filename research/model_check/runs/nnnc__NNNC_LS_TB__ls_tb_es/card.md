# Model card: nnnc / NNNC_LS_TB / plan ls_tb_es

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
- replay agreement: ls_tb_es/f02 pass (3465 bars, max diff +0.00000000), ls_tb_es/f03 pass (3850 bars, max diff +0.00000000), ls_tb_es/f04 pass (3850 bars, max diff +0.00000000), ls_tb_es/f05 pass (3850 bars, max diff +0.00000000), ls_tb_es/f06 pass (3850 bars, max diff +0.00000000), ls_tb_es/f07 pass (3850 bars, max diff +0.00000000), ls_tb_es/f08 pass (3850 bars, max diff +0.00000000), ls_tb_es/f09 pass (3850 bars, max diff +0.00000000), ls_tb_es/f10 pass (3850 bars, max diff +0.00000000), ls_tb_es/f11 pass (3850 bars, max diff +0.00000000), ls_tb_es/f12 pass (3850 bars, max diff +0.00000000), ls_tb_es/f13 pass (3850 bars, max diff +0.00000000), ls_tb_es/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['ls_tb_es/f02']
- warm-up parity (share of test bars with incomplete causal-input history): ls_tb_es/f02 0.000, ls_tb_es/f03 0.000, ls_tb_es/f04 0.000, ls_tb_es/f05 0.000, ls_tb_es/f06 0.000, ls_tb_es/f07 0.000, ls_tb_es/f08 0.000, ls_tb_es/f09 0.000, ls_tb_es/f10 0.000, ls_tb_es/f11 0.000, ls_tb_es/f12 0.000, ls_tb_es/f13 0.000, ls_tb_es/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5140 [+0.4827, +0.5456] | +0.4975 [+0.4679, +0.5242] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5181 [+0.5042, +0.5323] | +0.5022 [+0.4889, +0.5149] |
| tree | +0.5142 [+0.4957, +0.5345] | +0.5071 [+0.4876, +0.5244] |
| null | +0.5121 [+0.4807, +0.5429] | +0.5034 [+0.4746, +0.5309] |
| positive_control | +0.5928 [+0.5847, +0.6013] | +0.5974 [+0.5898, +0.6054] |
| model_minus_persistence | +0.0283 [-0.0123, +0.0675] | +0.0161 [-0.0237, +0.0573] |
| model_minus_linear | -0.0041 [-0.0359, +0.0279] | -0.0047 [-0.0311, +0.0212] |
| model_minus_tree | -0.0003 [-0.0225, +0.0199] | -0.0097 [-0.0261, +0.0049] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5960 [+0.5750, +0.6165] | +0.5670 [+0.5464, +0.5859] |
| persistence | +0.4933 [+0.4726, +0.5150] | +0.4896 [+0.4666, +0.5113] |
| linear | +0.5340 [+0.5229, +0.5450] | +0.5242 [+0.5130, +0.5348] |
| tree | +0.5713 [+0.5589, +0.5849] | +0.5579 [+0.5443, +0.5708] |
| null | +0.5437 [+0.5190, +0.5673] | +0.5278 [+0.5044, +0.5498] |
| positive_control | +0.7049 [+0.7007, +0.7093] | +0.7015 [+0.6976, +0.7058] |
| model_minus_persistence | +0.1027 [+0.0741, +0.1309] | +0.0774 [+0.0452, +0.1092] |
| model_minus_linear | +0.0620 [+0.0404, +0.0828] | +0.0429 [+0.0242, +0.0622] |
| model_minus_tree | +0.0248 [+0.0095, +0.0392] | +0.0091 [-0.0031, +0.0205] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.903; top-decile net +8.32 [-11.31, +27.80]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | -10.02 | -20.02 |
| 2 | 51694 | -3.36 | -13.36 |
| 3 | 51694 | +7.12 | -2.88 |
| 4 | 51694 | +11.94 | +1.94 |
| 5 | 51694 | +10.95 | +0.95 |
| 6 | 51694 | +15.36 | +5.36 |
| 7 | 51694 | +17.64 | +7.64 |
| 8 | 51694 | +15.89 | +5.89 |
| 9 | 51694 | +14.53 | +4.53 |
| 10 | 51694 | +18.32 | +8.32 |

**late**: monotonicity -0.042; top-decile net -1.10 [-23.57, +20.64]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +4.29 | -5.71 |
| 2 | 60000 | -4.24 | -14.24 |
| 3 | 60000 | -7.04 | -17.05 |
| 4 | 60000 | -2.54 | -12.54 |
| 5 | 60000 | -5.39 | -15.39 |
| 6 | 60000 | -8.99 | -18.99 |
| 7 | 60000 | -14.15 | -24.15 |
| 8 | 60000 | -12.28 | -22.28 |
| 9 | 60001 | -0.50 | -10.50 |
| 10 | 59999 | +8.90 | -1.10 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5076 [+0.4723, +0.5441] | +0.4898 [+0.4566, +0.5216] |
| bbw_hi=True | +0.5131 [+0.4818, +0.5445] | +0.5068 [+0.4792, +0.5312] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5140 [+0.4827, +0.5456] | +0.4975 [+0.4679, +0.5242] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5174 [+0.4763, +0.5617] | +0.4963 [+0.4607, +0.5313] |
| pair=AVAX/USDT | +0.5342 [+0.4904, +0.5767] | +0.4852 [+0.4420, +0.5250] |
| pair=BCH/USDT | +0.5085 [+0.4684, +0.5541] | +0.5112 [+0.4703, +0.5502] |
| pair=DOT/USDT | +0.5128 [+0.4618, +0.5608] | +0.4990 [+0.4613, +0.5363] |
| pair=LINK/USDT | +0.4962 [+0.4498, +0.5419] | +0.4780 [+0.4332, +0.5174] |
| pair=LTC/USDT | +0.5019 [+0.4546, +0.5500] | +0.5010 [+0.4540, +0.5442] |
| pair=NEAR/USDT | +0.5275 [+0.4846, +0.5681] | +0.5122 [+0.4757, +0.5450] |
| pair=SOL/USDT | +0.5178 [+0.4741, +0.5618] | +0.4927 [+0.4501, +0.5344] |
| pair=XRP/USDT | +0.5265 [+0.4806, +0.5758] | +0.5031 [+0.4580, +0.5453] |
| pair=ZEC/USDT | +0.5300 [+0.4958, +0.5645] | +0.5046 [+0.4732, +0.5353] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5140 [+0.4827, +0.5456] | +0.4975 [+0.4679, +0.5242] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5003 [+0.4645, +0.5376] | +0.4933 [+0.4585, +0.5256] |
| volreg_on=True | +0.5198 [+0.4811, +0.5578] | +0.5072 [+0.4708, +0.5398] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| ls_tb_es/f02 | +0.079579 | False | +0.007394 | unavailable | unavailable |
| ls_tb_es/f03 | +0.068572 | False | +0.022537 | unavailable | unavailable |
| ls_tb_es/f04 | +0.055494 | False | +0.004000 | unavailable | unavailable |
| ls_tb_es/f05 | +0.064518 | False | +0.005443 | unavailable | unavailable |
| ls_tb_es/f06 | +0.056347 | False | +0.021600 | unavailable | unavailable |
| ls_tb_es/f07 | +0.065523 | False | +0.019563 | unavailable | unavailable |
| ls_tb_es/f08 | +0.041945 | False | -0.007079 | unavailable | unavailable |
| ls_tb_es/f09 | +0.056466 | False | -0.000976 | unavailable | unavailable |
| ls_tb_es/f10 | +0.059452 | False | -0.023113 | unavailable | unavailable |
| ls_tb_es/f11 | +0.054028 | False | -0.000937 | unavailable | unavailable |
| ls_tb_es/f12 | +0.068619 | False | -0.000140 | unavailable | unavailable |
| ls_tb_es/f13 | +0.076056 | False | +0.007346 | unavailable | unavailable |
| ls_tb_es/f14 | +0.078485 | False | +0.010690 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 2298c6e74ff05c38; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

