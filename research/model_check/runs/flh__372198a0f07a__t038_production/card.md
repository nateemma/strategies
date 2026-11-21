# Model card: flh / 372198a0f07a / plan t038_production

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
- replay agreement: t038_production/f02 pass (2880 bars, max diff +0.00000000), t038_production/f04 pass (2880 bars, max diff +0.00000000), t038_production/f06 pass (2880 bars, max diff +0.00000000), t038_production/f08 pass (2880 bars, max diff +0.00000000), t038_production/f11 pass (2880 bars, max diff +0.00000000), t038_production/f14 pass (2880 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): none
- short-history folds (shared fixed input scaler shift > threshold): none
- warm-up parity (share of test bars with incomplete causal-input history): t038_production/f02 0.000, t038_production/f04 0.000, t038_production/f06 0.000, t038_production/f08 0.000, t038_production/f11 0.000, t038_production/f14 0.000

### Skill vs realised forward return (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.5037 [+0.4575, +0.5509] | +0.5056 [+0.4606, +0.5510] |
| persistence | +0.4804 [+0.4449, +0.5150] | +0.4857 [+0.4439, +0.5281] |
| linear | +0.5333 [+0.5081, +0.5592] | +0.5134 [+0.4823, +0.5448] |
| tree | +0.5248 [+0.4924, +0.5566] | +0.5082 [+0.4696, +0.5499] |
| null | +0.4865 [+0.4418, +0.5315] | +0.4997 [+0.4579, +0.5455] |
| positive_control | +0.5287 [+0.5191, +0.5384] | +0.5332 [+0.5221, +0.5437] |
| model_minus_persistence | +0.0233 [-0.0438, +0.0921] | +0.0199 [-0.0527, +0.0930] |
| model_minus_linear | -0.0296 [-0.0661, +0.0095] | -0.0078 [-0.0390, +0.0244] |
| model_minus_tree | -0.0211 [-0.0492, +0.0080] | -0.0026 [-0.0124, +0.0079] |

### Skill vs own target (auc, 95% CI)

| scorer | early | late |
|---|---|---|
| model | +0.9692 [+0.9619, +0.9767] | +0.9565 [+0.9477, +0.9655] |
| persistence | +0.3102 [+0.2783, +0.3436] | +0.2926 [+0.2624, +0.3237] |
| linear | +0.9095 [+0.8988, +0.9197] | +0.9166 [+0.9073, +0.9267] |
| tree | +0.9673 [+0.9603, +0.9743] | +0.9555 [+0.9477, +0.9632] |
| null | +0.5175 [+0.4864, +0.5512] | +0.5869 [+0.5572, +0.6156] |
| positive_control | +0.8119 [+0.8072, +0.8164] | +0.7856 [+0.7805, +0.7902] |
| model_minus_persistence | +0.6590 [+0.6226, +0.6929] | +0.6639 [+0.6279, +0.6981] |
| model_minus_linear | +0.0597 [+0.0540, +0.0658] | +0.0398 [+0.0338, +0.0456] |
| model_minus_tree | +0.0019 [-0.0004, +0.0044] | +0.0010 [-0.0022, +0.0041] |

### Economic shape (mean realised forward return per prediction decile, bp)

**early**: monotonicity +0.903; top-decile net +52.81 [+12.70, +96.38]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25920 | -9.18 | -19.18 |
| 2 | 25921 | -10.43 | -20.43 |
| 3 | 25919 | -3.37 | -13.37 |
| 4 | 25921 | -3.09 | -13.09 |
| 5 | 25919 | +2.67 | -7.33 |
| 6 | 25787 | -2.79 | -12.79 |
| 7 | 26053 | +16.46 | +6.46 |
| 8 | 25920 | -1.68 | -11.68 |
| 9 | 25920 | +7.84 | -2.16 |
| 10 | 25920 | +62.81 | +52.81 |

**late**: monotonicity +0.455; top-decile net +27.05 [-31.74, +83.61]

| decile | n | gross | net |
|---|---|---|---|
| 1 | 25440 | -14.87 | -24.87 |
| 2 | 25440 | -8.78 | -18.78 |
| 3 | 25440 | -7.93 | -17.93 |
| 4 | 25440 | -15.08 | -25.08 |
| 5 | 25440 | -19.43 | -29.43 |
| 6 | 25440 | -23.66 | -33.66 |
| 7 | 25440 | +0.57 | -9.43 |
| 8 | 25440 | -14.56 | -24.56 |
| 9 | 25440 | -2.97 | -12.97 |
| 10 | 25440 | +37.05 | +27.05 |

### Skill by view (auc vs realised forward return)

**bbw_hi**

| value | early | late |
|---|---|---|
| bbw_hi=False | +0.4706 [+0.4076, +0.5347] | +0.5048 [+0.4453, +0.5687] |
| bbw_hi=True | +0.5210 [+0.4797, +0.5609] | +0.5085 [+0.4591, +0.5589] |

- candidate: unavailable
**pair**

| value | early | late |
|---|---|---|
| pair=AAVE/USDT | +0.5201 [+0.4693, +0.5700] | +0.4874 [+0.4329, +0.5415] |
| pair=AVAX/USDT | +0.4890 [+0.4336, +0.5445] | +0.5101 [+0.4574, +0.5668] |
| pair=BCH/USDT | +0.5133 [+0.4637, +0.5641] | +0.5127 [+0.4622, +0.5649] |
| pair=DOT/USDT | +0.5075 [+0.4492, +0.5653] | +0.5061 [+0.4536, +0.5573] |
| pair=LINK/USDT | +0.5069 [+0.4481, +0.5676] | +0.4894 [+0.4358, +0.5481] |
| pair=LTC/USDT | +0.4864 [+0.4161, +0.5520] | +0.5088 [+0.4499, +0.5687] |
| pair=NEAR/USDT | +0.5086 [+0.4608, +0.5556] | +0.5005 [+0.4467, +0.5534] |
| pair=SOL/USDT | +0.5089 [+0.4500, +0.5667] | +0.5105 [+0.4522, +0.5688] |
| pair=XRP/USDT | +0.4612 [+0.4028, +0.5211] | +0.5126 [+0.4523, +0.5780] |
| pair=ZEC/USDT | +0.5342 [+0.4912, +0.5763] | +0.5190 [+0.4598, +0.5789] |

**short_warmup**

| value | early | late |
|---|---|---|
| short_warmup=False | +0.5037 [+0.4575, +0.5509] | +0.5056 [+0.4606, +0.5510] |

**volreg_on**

| value | early | late |
|---|---|---|
| volreg_on=False | +0.4873 [+0.4304, +0.5513] | +0.4883 [+0.4361, +0.5441] |
| volreg_on=True | +0.5231 [+0.4682, +0.5770] | +0.5223 [+0.4636, +0.5803] |

### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|
| t038_production/f02 | +0.200577 | False | +0.005498 | -0.05146507 | 61 |
| t038_production/f04 | +0.289594 | False | +0.006689 | -0.02980443 | 99 |
| t038_production/f06 | +0.273146 | False | +0.007397 | -0.00124541 | 98 |
| t038_production/f08 | +0.327601 | False | +0.001150 | 0.00193521 | 82 |
| t038_production/f11 | +0.312867 | False | +0.004181 | 0.01604074 | 78 |
| t038_production/f14 | +0.211571 | False | +0.005375 | -0.00461307 | 58 |

## Provenance

- judged eras: early, late; bars per era: {'early': 259200, 'late': 254400}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter flh@1
- plan sha 4d4bd5caae1e6ec9; commit 9dcd5ade; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

