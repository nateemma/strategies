# Model card: nnnc / NNNC_NI_B32 / plan ni_b32

## Verdict (trading): **INCOMPLETE**

MODEL_PASS makes this model eligible for backtested arms; MODEL_FAIL is grounds to diagnose the model before running arms. Neither adopts nor rejects a strategy: adoption is decided by cost- and stop-aware backtest P&L (Constitution III).

| condition | holds |
|---|---|
| early_present | no |
| late_present | no |

### Instrument checks

- null at chance (two-sided 0.001): {'early': None, 'late': None}
- positive control above chance: {'early': None, 'late': None}
- label agreement: +1.000000 (minimum 0.995)
- replay agreement: ni_b32/f02 pass (3465 bars, max diff +0.00000000), ni_b32/f03 pass (3850 bars, max diff +0.00000000), ni_b32/f04 pass (3850 bars, max diff +0.00000000), ni_b32/f05 pass (3850 bars, max diff +0.00000000), ni_b32/f06 pass (3850 bars, max diff +0.00000000), ni_b32/f07 pass (3850 bars, max diff +0.00000000), ni_b32/f08 pass (3850 bars, max diff +0.00000000), ni_b32/f09 pass (3850 bars, max diff +0.00000000), ni_b32/f10 pass (3850 bars, max diff +0.00000000), ni_b32/f11 pass (3850 bars, max diff +0.00000000), ni_b32/f12 pass (3850 bars, max diff +0.00000000), ni_b32/f13 pass (3850 bars, max diff +0.00000000), ni_b32/f14 pass (3850 bars, max diff +0.00000000)
- collapsed folds: none
- void folds (Constitution XI 1.2.0): ['ni_b32/f02', 'ni_b32/f03', 'ni_b32/f04', 'ni_b32/f05', 'ni_b32/f06', 'ni_b32/f07', 'ni_b32/f08', 'ni_b32/f09', 'ni_b32/f10', 'ni_b32/f11', 'ni_b32/f12', 'ni_b32/f13', 'ni_b32/f14']
- short-history folds (shared fixed input scaler shift > threshold): ['ni_b32/f02', 'ni_b32/f03', 'ni_b32/f04', 'ni_b32/f05', 'ni_b32/f06', 'ni_b32/f07', 'ni_b32/f08', 'ni_b32/f09', 'ni_b32/f10', 'ni_b32/f11', 'ni_b32/f12', 'ni_b32/f13', 'ni_b32/f14']
- warm-up parity (share of test bars with incomplete causal-input history): 

### Skill vs realised forward return (auc, 95% CI)

| scorer |  |
|---|
| model |  |
| persistence |  |
| linear |  |
| tree |  |
| null |  |
| positive_control |  |
| model_minus_persistence |  |
| model_minus_linear |  |
| model_minus_tree |  |

### Skill vs own target (auc, 95% CI)

| scorer |  |
|---|
| model |  |
| persistence |  |
| linear |  |
| tree |  |
| null |  |
| positive_control |  |
| model_minus_persistence |  |
| model_minus_linear |  |
| model_minus_tree |  |

### Economic shape (mean realised forward return per prediction decile, bp)

### Skill by view (auc vs realised forward return)

- bbw_hi: unavailable
- candidate: unavailable
- pair: unavailable
- short_warmup: unavailable
- volreg_on: unavailable
### Training health

| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |
|---|---|---|---|---|---|

## Provenance

- judged eras: early, late; bars per era: {}
- pass bar 057-v1; seed 1; cost 10.0 bp; adapter nnnc@1
- plan sha 2068308d2e40773f; commit dae7e508; extra plans none
- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are byte-identical, SC-003)

