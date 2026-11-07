# Sandbox verification (042)

Sandbox vs freqtrade on existing records. **Screens only; never a verdict.**
Tolerances frozen in `verification_preregistration.json`.

## Ratings

| Class | Rating | Gain error (pp) | Rows | Misses |
|---|---|---:|---:|---|
| add | **VERIFIED** | 0.05 | 1 | none |
| cap | **VERIFIED** | 0.55 | 5 | none |
| exit | **VERIFIED** | 0.02 | 2 | none |
| gate | **VERIFIED** | 0.01 | 1 | none |
| sizer | **VERIFIED** | 0.18 | 2 | none |

## Rows

| Class | Arm | Control | Seed | Match arm / ctl | Max wallet diff arm / ctl (pp) | Gain replay vs real (pp) | Pass |
|---|---|---|---|---|---|---|---|
| sizer | cs_aro | w_aro | 1 | 0.995 / 0.995 | 0.05 / 0.05 | early +4.85 vs +4.85; late +3.65 vs +3.66 | yes |
| sizer | cs_aro_s2 | w_aro_s2c | 2 | 0.995 / 0.994 | 0.05 / 0.12 | early +2.07 vs +2.07; late +0.15 vs +0.32 | yes |
| gate | sw_aro_gate | sw_aro_gateoff | 1 | 1.000 / 1.000 | 0.00 / 0.01 | early -0.82 vs -0.81; late -6.21 vs -6.21 | yes |
| exit | sw_aro_c2 | wf_aro_a029 | 1 | 1.000 / 1.000 | 0.01 / 0.01 | early +7.28 vs +7.27; late +0.62 vs +0.62 | yes |
| exit | wf_aro_g24 | wf_aro_a029 | 1 | 1.000 / 1.000 | 0.02 / 0.01 | early +5.58 vs +5.56; late +1.69 vs +1.69 | yes |
| cap | mt2brc | mt2b | 1 | 0.996 / 0.997 | 0.16 / 0.16 | early -0.98 vs -1.06; late +0.67 vs +0.57 | yes |
| cap | mt2brc_s2 | mt2b_s2 | 2 | 0.996 / 0.996 | 0.19 / 0.42 | early -8.89 vs -8.65; late +0.80 vs +1.24 | yes |
| cap | mt2brc_e12 | mt2b_e12 | ensemble | 0.994 / 0.996 | 0.42 / 0.42 | early -13.85 vs -13.59; late -2.19 vs -2.22 | yes |
| cap | mt2b_e12 | mt2b | seed average | 0.996 / 0.997 | 0.42 / 0.16 | early +4.25 vs +4.08; late +0.32 vs -0.23 | yes |
| cap | y22brc | y22b | 1 | 0.996 / 0.995 | 0.26 / 0.11 | all +23.99 vs +24.12 | yes |
| add | cs_aro_hp | cs_aro | 1 | 0.992 / 0.995 | 0.10 / 0.05 | early +3.13 vs +3.14; late +6.78 vs +6.84 | yes |

## Divergences by book

| Book | Cause | Trades | Size (pp, absolute) |
|---|---|---:|---:|
| cs_aro | other: entry only in the replay | 1 | 0.04 |
| cs_aro | pair re-sequencing: the pair was held in the replay | 1 | 0.04 |
| cs_aro | wallet contention | 1 | 0.04 |
| cs_aro | fills: same entry, different exit | 1 | 0.03 |
| cs_aro | fills: stake differs | 0 | 0.03 |
| cs_aro_hp | fills: same entry, different exit | 2 | 0.13 |
| cs_aro_hp | pair re-sequencing: the pair was held in the replay | 1 | 0.05 |
| cs_aro_hp | other: entry only in the replay | 1 | 0.04 |
| cs_aro_hp | wallet contention | 1 | 0.04 |
| cs_aro_hp | fills: stake differs | 0 | 0.03 |
| cs_aro_s2 | other: entry only in the replay | 1 | 0.04 |
| cs_aro_s2 | pair re-sequencing: the pair was held in the replay | 1 | 0.04 |
| cs_aro_s2 | wallet contention | 1 | 0.04 |
| cs_aro_s2 | fills: same entry, different exit | 1 | 0.03 |
| cs_aro_s2 | fills: stake differs | 0 | 0.03 |
| mt2b | other: entry only in the replay | 4 | 0.27 |
| mt2b | pair re-sequencing: the pair was held in the replay | 4 | 0.27 |
| mt2b | wallet contention | 2 | 0.17 |
| mt2b | fills: stake differs | 0 | 0.11 |
| mt2b_e12 | pair re-sequencing: the pair was held in the replay | 5 | 1.65 |
| mt2b_e12 | wallet contention | 2 | 0.78 |
| mt2b_e12 | other: entry only in the replay | 4 | 0.42 |
| mt2b_e12 | fills: stake differs | 0 | 0.10 |
| mt2b_e12 | fills: same entry, different exit | 1 | 0.08 |
| mt2b_s2 | pair re-sequencing: the pair was held in the replay | 5 | 1.50 |
| mt2b_s2 | wallet contention | 4 | 0.94 |
| mt2b_s2 | other: entry only in the replay | 3 | 0.26 |
| mt2b_s2 | fills: stake differs | 1 | 0.10 |
| mt2brc | other: entry only in the replay | 5 | 0.32 |
| mt2brc | pair re-sequencing: the pair was held in the replay | 4 | 0.22 |
| mt2brc | wallet contention | 3 | 0.21 |
| mt2brc | fills: stake differs | 0 | 0.08 |
| mt2brc_e12 | pair re-sequencing: the pair was held in the replay | 6 | 1.67 |
| mt2brc_e12 | wallet contention | 3 | 0.82 |
| mt2brc_e12 | other: entry only in the replay | 4 | 0.57 |
| mt2brc_e12 | fills: same entry, different exit | 1 | 0.08 |
| mt2brc_e12 | fills: stake differs | 0 | 0.08 |
| mt2brc_s2 | other: entry only in the replay | 3 | 0.40 |
| mt2brc_s2 | pair re-sequencing: the pair was held in the replay | 4 | 0.34 |
| mt2brc_s2 | wallet contention | 3 | 0.21 |
| mt2brc_s2 | fills: stake differs | 0 | 0.08 |
| sw_aro_c2 | fills: stake differs | 0 | 0.05 |
| sw_aro_gate | fills: stake differs | 0 | 0.02 |
| sw_aro_gateoff | fills: stake differs | 0 | 0.05 |
| w_aro | other: entry only in the replay | 2 | 0.08 |
| w_aro | pair re-sequencing: the pair was held in the replay | 1 | 0.04 |
| w_aro | fills: same entry, different exit | 1 | 0.03 |
| w_aro | fills: stake differs | 0 | 0.03 |
| w_aro_s2c | pair re-sequencing: the pair was held in the replay | 2 | 0.91 |
| w_aro_s2c | other: entry only in the replay | 3 | 0.81 |
| w_aro_s2c | fills: stake differs | 0 | 0.02 |
| wf_aro_a029 | fills: stake differs | 0 | 0.05 |
| wf_aro_g24 | fills: stake differs | 0 | 0.04 |
| y22b | fills: same entry, different exit | 4 | 1.94 |
| y22b | fills: stake differs | 26 | 0.09 |
| y22brc | fills: same entry, different exit | 1 | 0.75 |
| y22brc | wallet contention | 2 | 0.20 |
| y22brc | fills: stake differs | 7 | 0.05 |
| y22brc | pair re-sequencing: the pair was held in freqtrade | 1 | 0.02 |

## Replay fixes

- 2026-11-07, `research/exit_coupling/paths.py replay`: fills: freqtrade's should_exit orders Stoploss, ROI, Trailing stoploss, so a stop raised above its post-fill level comes after ROI on the same bar; the replay always checked the stop first. One SOL/USDT trade on 2025-01-19 hit both on a wide bar. Effect: wf_aro_a029 f08 wallet difference 0.733 pp -> 0.01 pp; the same trade moved sw_aro_gate, sw_aro_gateoff and sw_aro_c2 by the same amount.
- 2026-11-07, `research/rules_sandbox/replay.py walk`: wallet contention: an add's stake was tied up from the trade's entry instead of from the add's own fill, so entries were refused too early while a later add was still in the future. Effect: cs_aro_hp f04 refusals and re-sequenced entries removed.
- 2026-11-07, `research/rules_sandbox/cache.py build-bars, replay.py`: fills: the price tick was inferred from the smallest gap in a window's prices (0.0043 on SOL/USDT f04). Backtesting.price_pair_prec is per pair and month from get_tick_size_over_time (0.0001 there), fixed on the trade at its open. A stop placed at the market on the bar grace ends rounded above the high and filled at the open instead. Effect: cs_aro max wallet difference 0.204 -> 0.046 pp; cs_aro_hp 0.847 -> 0.103 pp.
- 2026-11-07, `research/rules_sandbox/replay.py walk (and research R1)`: pair re-sequencing: within a bar freqtrade processes pairs holding open trades first (Backtesting._time_pair_generator_det), so their exits free stake before any new entry. The replay used whitelist order alone, so on a wallet-bound bar it refused entries that freqtrade made. First seen on SOL/USDT 2022-05-11 14:00. Effect: y22b f01 trades matched 698 of 716 -> 716 of 716; sizer rating to VERIFIED with the w_aro_s2c snapshot fix.
- 2026-11-07, `research/rules_sandbox/books.py _overlay`: fills: atr and guard_metric on the long-history bars differ from what the strategy saw through warm-up; replay now reads the fold's table values for them. Effect: cs_aro trade match 0.993 -> 0.995.
- 2026-11-07, `research/rules_sandbox/snapshot.py`: not a replay defect: w_aro_s2c was snapshotted with seed-1 width cuts instead of its own class's seed-2 cuts. Effect: see the sizer row.
- 2026-11-07, `research/rules_sandbox/cache.py build_tr_weights`: fills: stake weights were built from the local history store alone; TransitionSignalMixin._tr_probs first updates the store with the run's own candles, which matters where local history starts late, so such bars fell back to weight 1. Effect: y22b transition weights agree with freqtrade's tags on 100% of trades; f00 wallet difference 0.53 -> 0.11 pp.
