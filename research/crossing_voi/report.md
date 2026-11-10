# 047 Crossing-event value-of-information screen on the gbb width book — report

Spec `specs/047-crossing-event-voi/`. Rule `preregistration.json` (commit `2a7e5cfc`), committed before stage 1 read any P&L. **A screen**: offline, nothing adopted.

## SUMMARY

**Verdict: NO_CANDIDATE**

- **Which crossings are predictable** (mechanical forecaster, late-era BA on the book's trades): `stc75|down|4` 0.948, `aroon_x|down|4` 0.915, `fss_p09|down|4` 0.914, `ppo0|down|16` 0.913, `guard_m09|up|16` 0.892.
- **Which are worth knowing beyond the trade's own return**: 1 of 162 eligible rows pass stage 1 (raw and decile-stratified gain > p99 in late and E0); 51 pass on raw gain alone. Expected by chance: 0.0 (random-control rate 0.0).
- **Does a causal forecast keep the value**: 0 of 1 survivors (none).
- **Why the lists differ**: see the tables — a predictable crossing is mostly present-state geometry; its P&L value, where any, has to survive stratification by the trade's own return.

## Instrument

- **a_native**: OK — `{"bars": 1701594, "agreement": 1.0, "jaccard_crossing_sets": 1.0}`
- **e_trade_table**: OK — `{"n": 1583, "hash": "628b47a6a10ab7fcf3074398807aeb0fc81d2838", "registered": [1583, "628b47a6a10ab7fcf3074398807aeb0fc81d2838"]}`
- **b_zlema_causal**: OK — `{"checks": 20000, "max_rel_diff": 0.0}`
- **c_positive_control**: OK — `{}`
- **d_random_control**: OK — `{}`
  - positive control h=ctl_fwd (h=16, the amended control): raw gain late +12.28 (p99 +3.34), E0 +18.90 (p99 +6.75); stratified late -0.51, E0 +0.13
  - positive control h=4: raw gain late -0.48 (p99 +8.18), E0 -0.39 (p99 +11.59); stratified late -6.41, E0 -20.28
  - positive control h=16: raw gain late +4.72 (p99 +3.81), E0 +7.70 (p99 +7.85); stratified late -2.21, E0 -0.37

Events: 332 rows, 168 eligible; excluded {'degenerate': 148, 'alias:ppo0': 8, 'alias:z_p2': 8}; aliases {'apo0': 'ppo0', 'bbp_p1': 'z_p2'}; alias candidates (Jaccard) {'ctl_bbmid~base:bb_position|0.0': 0.9815, 'cci_p100~CCI:cci|100.0': 0.4596, 'cci_m100~CCI:cci|-100.0': 0.3145, 'close_cloud_top~close|Ichimoku:senkou_span_a': 0.438}.

## Stage 1 — top 20 by the pre-registered statistic

| event | side | early | late (p99) | E0 (p99) | strat late (p99) | strat E0 (p99) | pass |
|---|---|---|---|---|---|---|---|
| `fwr_p09|up|48` | 1 | +4.33 | +9.54 (+4.06) | +16.24 (+5.93) | +5.37 (+3.13) | +5.19 (+4.64) | **PASS** |
| `fwr_p09|down|48` | 1 | +4.39 | +9.62 (+3.71) | +16.10 (+6.59) | +5.43 (+3.36) | +5.14 (+5.15) | raw |
| `ema_x|up|48` | 1 | +4.53 | +8.72 (+4.00) | +15.24 (+6.93) | +3.66 (+3.78) | +6.99 (+4.99) | raw |
| `fss_p09|up|4` | 1 | +0.53 | +6.38 (+5.62) | +8.51 (+6.16) | +5.21 (+5.33) | +5.44 (+5.83) | raw |
| `rsi70|up|48` | 1 | +6.58 | +11.08 (+6.94) | +19.22 (+11.20) | +4.77 (+6.10) | +8.73 (+9.15) | raw |
| `guard_m09|up|4` | 1 | +4.16 | +10.14 (+7.80) | +12.06 (+10.01) | +6.63 (+7.53) | +6.13 (+9.42) | raw |
| `z_p2|up|16` | 1 | +9.30 | +11.38 (+7.44) | +21.69 (+12.64) | +5.22 (+8.18) | +8.13 (+11.16) | raw |
| `di_x|up|16` | 1 | +3.01 | +5.51 (+3.88) | +11.11 (+7.58) | +2.11 (+4.03) | +4.02 (+6.02) | raw |
| `fss_0|up|4` | 1 | +2.53 | +6.43 (+4.02) | +8.38 (+7.73) | +2.10 (+3.78) | +3.05 (+7.18) | raw |
| `fwr_0|down|16` | 1 | +1.51 | +1.50 (+4.30) | +4.44 (+5.15) | +1.65 (+3.76) | +2.46 (+4.57) | – |
| `fwr_p09|up|16` | 1 | +6.44 | +12.91 (+8.84) | +19.41 (+12.01) | +2.82 (+9.42) | +12.99 (+11.71) | raw |
| `ema_x|up|16` | 1 | +6.58 | +12.23 (+10.95) | +16.78 (+11.28) | +1.84 (+9.23) | +10.60 (+10.06) | raw |
| `mfi20|up|4` | 1 | +2.26 | +14.11 (+8.10) | +7.48 (+9.02) | +7.93 (+8.07) | +2.37 (+8.62) | – |
| `ema_x|down|96` | 1 | +0.59 | +2.38 (+6.38) | +6.24 (+8.53) | +1.25 (+4.96) | +3.66 (+7.46) | – |
| `stc25|down|16` | 0 | +0.56 | +2.08 (+5.69) | +4.37 (+8.23) | +1.55 (+5.74) | +1.58 (+6.85) | – |
| `psar_flip|up|4` | 1 | +3.88 | +10.14 (+7.58) | +23.40 (+10.38) | +1.25 (+7.54) | +12.17 (+9.78) | raw |
| `sma_x|down|16` | 0 | +0.39 | +1.74 (+7.62) | +3.00 (+12.67) | +1.28 (+8.08) | +1.12 (+10.86) | – |
| `aroon_x|down|16` | 0 | +0.58 | +3.18 (+4.57) | +5.54 (+5.72) | +1.07 (+3.61) | +2.13 (+4.84) | – |
| `trix0|down|16` | 0 | +0.71 | +3.00 (+8.56) | +2.86 (+12.48) | +2.10 (+8.38) | +0.96 (+11.56) | – |
| `kst0|down|16` | 0 | +0.57 | +2.56 (+7.23) | +3.01 (+12.46) | +1.64 (+7.17) | +0.89 (+11.73) | – |

### Survivors vs 045 (the series' cache columns in 045 stage 1)

| event | 045 | group |
|---|---|---|
| `fwr_p09|up|48` | `base:fisher_wr` fail ρ +0.53 | 0 |

## Stage 0 — mechanical predictability (BA on the book's trades; candidates in brackets)

- h=4: `stc75|down` E0 0.946 / early 0.950 / late 0.948 [0.926]; `aroon_x|down` E0 0.932 / early 0.903 / late 0.915 [0.879]; `fss_p09|down` E0 0.894 / early 0.893 / late 0.914 [0.866]; `fss_m09|up` E0 0.925 / early 0.904 / late 0.892 [0.912]; `vortex_x|down` E0 0.900 / early 0.881 / late 0.880 [0.798]; `z_m2|up` E0 0.819 / early 0.867 / late 0.837 [0.839]; `guard_m09|up` E0 0.813 / early 0.832 / late 0.832 [0.920]; `fwr_0|down` E0 0.868 / early 0.821 / late 0.828 [0.760]
- h=16: `ppo0|down` E0 0.917 / early 0.935 / late 0.913 [0.843]; `guard_m09|up` E0 0.837 / early 0.862 / late 0.892 [0.855]; `rsi30|up` E0 0.820 / early 0.844 / late 0.875 [0.792]; `ao0|down` E0 0.826 / early 0.812 / late 0.875 [0.773]; `stc25|down` E0 0.847 / early 0.891 / late 0.874 [0.776]; `sma_x|down` E0 0.775 / early 0.841 / late 0.873 [0.800]; `stc75|down` E0 0.822 / early 0.919 / late 0.868 [0.757]; `kst0|down` E0 0.853 / early 0.844 / late 0.865 [0.870]
- h=48: `trix0|down` E0 0.756 / early 0.796 / late 0.835 [0.712]; `kst0|down` E0 0.733 / early 0.803 / late 0.822 [0.706]; `guard_m09|up` E0 0.758 / early 0.790 / late 0.820 [0.712]; `rsi30|up` E0 0.833 / early 0.804 / late 0.804 [0.707]; `sma_x|down` E0 0.718 / early 0.749 / late 0.776 [0.671]; `close_cloud_top|down` E0 0.762 / early 0.723 / late 0.743 [0.702]; `ema_x|down` E0 0.739 / early 0.662 / late 0.739 [0.666]; `close_ema200|down` E0 0.756 / early 0.685 / late 0.719 [0.701]
- h=96: `rsi30|up` E0 0.798 / early 0.758 / late 0.752 [0.650]; `guard_m09|up` E0 0.725 / early 0.703 / late 0.727 [0.634]; `trix0|down` E0 0.638 / early 0.648 / late 0.682 [0.630]; `sma_x|down` E0 0.624 / early 0.641 / late 0.653 [0.616]; `close_ema200|down` E0 0.657 / early 0.654 / late 0.652 [0.658]; `ema_x|down` E0 0.636 / early 0.635 / late 0.646 [0.617]; `trix0|up` E0 0.649 / early 0.755 / late 0.642 [0.620]; `rsi30|down` E0 0.652 / early 0.664 / late 0.641 [0.601]

## Stage 2 — forecast split and break-even

| event | forecaster | BA late | gain E0 / early / late | p95 E0 / early / late | pass | break-even BA |
|---|---|---|---|---|---|---|
| `fwr_p09|up|48` | mech | 0.572 | -7.22 / -0.45 / -6.85 | +6.47 / +2.68 / +3.97 | – | 0.666 |
| `fwr_p09|up|48` | I | 0.585 | +0.39 / +0.04 / +0.27 | +4.93 / +3.00 / +4.15 | – | 0.666 |
| `fwr_p09|up|48` | N | 0.552 | -3.08 / -0.92 / -2.48 | +4.89 / +2.20 / +3.14 | – | 0.666 |
| `ctl_bbmid|up|16` (ref) | mech | 0.559 | +7.90 / -0.80 / +5.57 | +4.38 / +1.50 / +2.82 | – | 0.705 |
| `ctl_bbmid|up|16` (ref) | I | 0.604 | -2.50 / -1.27 / +4.32 | +4.63 / +2.01 / +3.07 | – | 0.705 |
| `ctl_bbmid|up|16` (ref) | N | 0.589 | +0.11 / -1.76 / +0.02 | +3.65 / +2.08 / +3.31 | – | 0.705 |

## Caveats

- A screen: offline splits ignore re-sequencing (046 found clustered-burst wallet-ceiling effects in the real book).
- E0 is descriptive for the model (Y22 exits trained on later data).
- net5 = recorded profit − 5 bp/side; 15 bp figures are in stage1.json (gain15). The 036 cost model is not open.
- The late half is not blind to the width book (045 / 046 read it); the crossing events themselves were never read.
