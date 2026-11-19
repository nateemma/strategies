# Model card: nnnc / NNNC_LB_MHV / plan lb_mhv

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
- replay agreement: lb_mhv/f02 pass (3465 bars, max diff +0.00000000), lb_mhv/f03 pass (3850 bars, max diff +0.00000000), lb_mhv/f04 pass (3850 bars, max diff +0.00000000), lb_mhv/f05 pass (3850 bars, max diff +0.00000000), lb_mhv/f06 pass (3850 bars, max diff +0.00000000), lb_mhv/f07 pass (3850 bars, max diff +0.00000000), lb_mhv/f08 pass (3850 bars, max diff +0.00000000), lb_mhv/f09 pass (3850 bars, max diff +0.00000000), lb_mhv/f10 pass (3850 bars, max diff +0.00000000), lb_mhv/f11 pass (3850 bars, max diff +0.00000000), lb_mhv/f12 pass (3850 bars, max diff +0.00000000), lb_mhv/f13 pass (3850 bars, max diff +0.00000000), lb_mhv/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): ['lb_mhv/f02']
- warm-up parity (share of test bars with incomplete causal-input history): lb_mhv/f02 0.000, lb_mhv/f03 0.000, lb_mhv/f04 0.000, lb_mhv/f05 0.000, lb_mhv/f06 0.000, lb_mhv/f07 0.000, lb_mhv/f08 0.000, lb_mhv/f09 0.000, lb_mhv/f10 0.000, lb_mhv/f11 0.000, lb_mhv/f12 0.000, lb_mhv/f13 0.000, lb_mhv/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5011 [+0.4746, +0.5276] | +0.4979 [+0.4736, +0.5240] |
| persistence | +0.4858 [+0.4603, +0.5123] | +0.4813 [+0.4544, +0.5071] |
| linear | +0.5150 [+0.4998, +0.5307] | +0.4998 [+0.4838, +0.5156] |
| tree | +0.5131 [+0.4907, +0.5380] | +0.5035 [+0.4824, +0.5233] |
| null | +0.5082 [+0.4841, +0.5310] | +0.5014 [+0.4777, +0.5262] |
| positive_control | +0.5878 [+0.5793, +0.5968] | +0.5914 [+0.5835, +0.5995] |
| model_minus_persistence | +0.0153 [-0.0177, +0.0476] | +0.0166 [-0.0139, +0.0473] |
| model_minus_linear | -0.0140 [-0.0509, +0.0206] | -0.0019 [-0.0329, +0.0307] |
| model_minus_tree | -0.0120 [-0.0564, +0.0301] | -0.0056 [-0.0427, +0.0351] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5051 [+0.4837, +0.5272] | +0.4980 [+0.4784, +0.5191] |
| persistence | +0.5262 [+0.5060, +0.5475] | +0.5211 [+0.4986, +0.5430] |
| linear | +0.5462 [+0.5352, +0.5565] | +0.5416 [+0.5290, +0.5544] |
| tree | +0.5866 [+0.5709, +0.6026] | +0.5718 [+0.5575, +0.5857] |
| null | +0.5015 [+0.4814, +0.5204] | +0.4903 [+0.4714, +0.5097] |
| positive_control | +0.7099 [+0.7057, +0.7143] | +0.7061 [+0.7023, +0.7101] |
| model_minus_persistence | -0.0211 [-0.0494, +0.0078] | -0.0231 [-0.0478, +0.0034] |
| model_minus_linear | -0.0411 [-0.0694, -0.0147] | -0.0437 [-0.0676, -0.0173] |
| model_minus_tree | -0.0815 [-0.1161, -0.0496] | -0.0738 [-0.1013, -0.0434] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity -0.176; top-decile net +4.30 [-11.97, +20.90]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 51694 | +40.29 | +30.29 |
| 2 | 51694 | +14.13 | +4.13 |
| 3 | 51694 | +6.38 | -3.62 |
| 4 | 51694 | +7.79 | -2.21 |
| 5 | 51694 | +0.36 | -9.64 |
| 6 | 51694 | +0.86 | -9.14 |
| 7 | 51694 | +0.94 | -9.06 |
| 8 | 51694 | +4.25 | -5.75 |
| 9 | 51694 | +9.07 | -0.93 |
| 10 | 51694 | +14.30 | +4.30 |

**late**: monotonicity -0.418; top-decile net -11.68 [-28.21, +5.04]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 60000 | +30.31 | +20.31 |
| 2 | 60000 | -0.39 | -10.38 |
| 3 | 60000 | -4.27 | -14.27 |
| 4 | 60000 | -8.27 | -18.27 |
| 5 | 60000 | -12.75 | -22.75 |
| 6 | 60000 | -11.06 | -21.06 |
| 7 | 60000 | -14.49 | -24.49 |
| 8 | 60000 | -11.69 | -21.69 |
| 9 | 60000 | -7.66 | -17.66 |
| 10 | 60000 | -1.68 | -11.68 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.5131 [+0.4909, +0.5371] | +0.4981 [+0.4740, +0.5224] |
| bbw_hi=True | +0.4929 [+0.4570, +0.5311] | +0.4973 [+0.4658, +0.5320] |

**candidate**

| value | early | late |
|---|---|---|
| candidate=False | +0.5011 [+0.4746, +0.5276] | +0.4979 [+0.4736, +0.5240] |

**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5057 [+0.4660, +0.5437] | +0.5067 [+0.4746, +0.5404] |
| pair=AVAX/USDT | +0.4959 [+0.4547, +0.5402] | +0.4955 [+0.4639, +0.5328] |
| pair=BCH/USDT | +0.5104 [+0.4736, +0.5474] | +0.4896 [+0.4574, +0.5235] |
| pair=DOT/USDT | +0.5044 [+0.4643, +0.5435] | +0.5033 [+0.4707, +0.5369] |
| pair=LINK/USDT | +0.5095 [+0.4704, +0.5494] | +0.5059 [+0.4700, +0.5455] |
| pair=LTC/USDT | +0.4992 [+0.4597, +0.5378] | +0.4918 [+0.4572, +0.5250] |
| pair=NEAR/USDT | +0.4884 [+0.4497, +0.5276] | +0.5198 [+0.4846, +0.5576] |
| pair=SOL/USDT | +0.4996 [+0.4584, +0.5392] | +0.4893 [+0.4560, +0.5251] |
| pair=XRP/USDT | +0.5032 [+0.4625, +0.5434] | +0.4936 [+0.4589, +0.5305] |
| pair=ZEC/USDT | +0.4898 [+0.4530, +0.5258] | +0.4818 [+0.4434, +0.5219] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5011 [+0.4746, +0.5276] | +0.4979 [+0.4736, +0.5240] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.5121 [+0.4876, +0.5368] | +0.5040 [+0.4775, +0.5311] |
| volreg_on=True | +0.4951 [+0.4519, +0.5390] | +0.4875 [+0.4502, +0.5255] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| lb_mhv/f02 | +0.021510 | False | -0.021300 | unavailable | unavailable |
| lb_mhv/f03 | +0.039264 | False | -0.012433 | unavailable | unavailable |
| lb_mhv/f04 | +0.034625 | False | -0.016339 | unavailable | unavailable |
| lb_mhv/f05 | +0.025384 | False | -0.037645 | unavailable | unavailable |
| lb_mhv/f06 | +0.028830 | False | -0.026460 | unavailable | unavailable |
| lb_mhv/f07 | +0.047689 | False | -0.033465 | unavailable | unavailable |
| lb_mhv/f08 | +0.029661 | False | -0.026374 | unavailable | unavailable |
| lb_mhv/f09 | +0.037714 | False | -0.044721 | unavailable | unavailable |
| lb_mhv/f10 | +0.027613 | False | +0.014344 | unavailable | unavailable |
| lb_mhv/f11 | +0.030162 | False | -0.115283 | unavailable | unavailable |
| lb_mhv/f12 | +0.026070 | False | -0.019304 | unavailable | unavailable |
| lb_mhv/f13 | +0.033161 | False | +0.014448 | unavailable | unavailable |
| lb_mhv/f14 | +0.037307 | False | -0.023999 | unavailable | unavailable |

## Provenance

- judged eras: early, late; bars per era: {'early': 516940, 'late': 600000}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 98ff855b0771f21d; commit 84612a44; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

