# 059 forward-label discovery: summary

Source: `verdict.json` (late era read). Cells: 309; statuses: not_feasible 280, no_ceiling 22, incomplete 7

## Per input set

| set | base cols | covered folds | beyond volatility | best cell (own AUC lo − break-even) | feasible | Δ own AUC vs price-only |
|---|---|---|---|---|---|---|
| aro24 | 24 | 6/6 | True | vol_up_h8_all (0.170) | 0 | -  |
| raw8 | 8 | 6/6 | True | vol_up_h8_all (0.160) | 0 | -  |
| raw8_xa | 34 | 6/6 | True | vol_up_h8_all (0.169) | 0 | -  |
| both32 | - | 0/0 | None | - | 0 | -  |
| raw16 | - | 0/0 | None | - | 0 | -  |
| ni_ms_vr | - | 0/0 | None | - | 0 | -  |
| ni_ms_bv | - | 0/0 | None | - | 0 | -  |
| ni_of_trg | - | 0/0 | None | - | 0 | -  |
| ind045 | - | 0/0 | None | - | 0 | -  |
| sf049 | - | 0/0 | None | - | 0 | -  |
| dmd050 | - | 0/0 | None | - | 0 | -  |
| np051 | - | 0/0 | None | - | 0 | -  |
| depth053 | - | 0/0 | None | - | 0 | -  |

## Ranked cells (top 40 by early margin)

| set | label | status | learner | own AUC [lo] | break-even | p Holm | late own | late BE | late realised |
|---|---|---|---|---|---|---|---|---|---|
| har_xa | vol_up_h8_all | not_feasible | tree | 0.707 [0.685] | 0.500 | 0.0000 | - | - | - |
| har | vol_up_h8_all | not_feasible | tree | 0.691 [0.670] | 0.500 | 0.0000 | 0.702 | 0.500 | 16.9 |
| aro24 | vol_up_h8_all | not_feasible | tree | 0.690 [0.670] | 0.500 | 0.0000 | 0.697 | 0.500 | -5.1 |
| raw8_xa | vol_up_h8_all | not_feasible | tree | 0.692 [0.669] | 0.500 | 0.0000 | 0.704 | 0.500 | 59.6 |
| har_xa | vol_up_h16_all | not_feasible | tree | 0.694 [0.663] | 0.500 | 0.0000 | - | - | - |
| raw8 | vol_up_h8_all | not_feasible | tree | 0.678 [0.660] | 0.500 | 0.0000 | 0.685 | 0.500 | -4.7 |
| har_xa | range_hit_h8_all | not_feasible | linear | 0.679 [0.656] | 0.500 | 0.0000 | - | - | - |
| har | range_hit_h8_all | not_feasible | linear | 0.672 [0.651] | 0.500 | 0.0000 | 0.683 | 0.500 | -2.1 |
| har | vol_up_h16_all | not_feasible | tree | 0.679 [0.650] | 0.500 | 0.0000 | 0.695 | 0.500 | -26.3 |
| raw8 | range_hit_h8_all | not_feasible | tree | 0.665 [0.649] | 0.500 | 0.0000 | 0.676 | 0.500 | -1.9 |
| raw8_xa | range_hit_h8_all | not_feasible | tree | 0.671 [0.648] | 0.500 | 0.0000 | 0.695 | 0.500 | 33.7 |
| aro24 | vol_up_h16_all | not_feasible | tree | 0.673 [0.646] | 0.500 | 0.0000 | 0.682 | 0.500 | -14.7 |
| raw8_xa | vol_up_h16_all | not_feasible | tree | 0.676 [0.646] | 0.500 | 0.0000 | - | - | - |
| aro24 | range_hit_h8_all | not_feasible | tree | 0.662 [0.642] | 0.500 | 0.0000 | 0.683 | 0.500 | -3.6 |
| raw8 | vol_up_h16_all | not_feasible | tree | 0.665 [0.639] | 0.500 | 0.0000 | 0.671 | 0.500 | 11.2 |
| har_xa | range_hit_h16_all | not_feasible | linear | 0.651 [0.620] | 0.500 | 0.0000 | - | - | - |
| har | range_hit_h16_all | not_feasible | linear | 0.645 [0.616] | 0.500 | 0.0000 | - | - | - |
| raw8_xa | range_hit_h16_all | not_feasible | tree | 0.640 [0.611] | 0.500 | 0.0000 | 0.672 | 0.500 | 11.8 |
| raw8 | range_hit_h16_all | not_feasible | tree | 0.634 [0.610] | 0.500 | 0.0000 | - | - | - |
| har | range_hit_h96_all | not_feasible | linear | 0.651 [0.604] | 0.500 | 0.0000 | - | - | - |
| aro24 | range_hit_h16_all | not_feasible | tree | 0.632 [0.604] | 0.500 | 0.0000 | 0.658 | 0.500 | -24.2 |
| har_xa | range_hit_h96_all | not_feasible | linear | 0.654 [0.603] | 0.500 | 0.0000 | - | - | - |
| aro24 | range_hit_h96_all | not_feasible | tree | 0.630 [0.586] | 0.500 | 0.0000 | - | - | - |
| raw8 | bfirst_k2_h48_burst | not_feasible | tree | 0.638 [0.581] | 0.500 | 0.0000 | - | - | - |
| raw8 | range_hit_h96_all | not_feasible | linear | 0.625 [0.580] | 0.500 | 0.0000 | - | - | - |
| aro24 | bfirst_k2_h48_burst | not_feasible | tree | 0.635 [0.579] | 0.500 | 0.0000 | - | - | - |
| raw8_xa | range_hit_h96_all | not_feasible | tree | 0.628 [0.575] | 0.500 | 0.0000 | - | - | - |
| har | bfirst_k2_h48_burst | not_feasible | tree | 0.629 [0.571] | 0.500 | 0.0000 | - | - | - |
| raw8 | bfirst_k2_h48_all | not_feasible | tree | 0.628 [0.572] | 0.520 | 0.0000 | - | - | - |
| aro24 | bfirst_k2_h48_all | not_feasible | tree | 0.627 [0.570] | 0.520 | 0.0000 | - | - | - |
| raw8 | bfirst_k2_h16_burst | not_feasible | tree | 0.618 [0.566] | 0.524 | 0.0000 | - | - | - |
| raw8_xa | bfirst_k2_h48_burst | not_feasible | linear | 0.606 [0.542] | 0.500 | 0.0000 | - | - | - |
| aro24 | bfirst_k2_h16_burst | not_feasible | tree | 0.616 [0.565] | 0.524 | 0.0000 | - | - | - |
| har | bfirst_k2_h16_burst | not_feasible | tree | 0.614 [0.561] | 0.524 | 0.0480 | - | - | - |
| har_xa | bfirst_k2_h48_burst | not_feasible | tree | 0.614 [0.536] | 0.500 | 0.0490 | - | - | - |
| har | bfirst_k2_h48_all | not_feasible | tree | 0.613 [0.556] | 0.520 | 0.0000 | - | - | - |
| raw8_xa | bfirst_k2_h48_all | not_feasible | linear | 0.620 [0.553] | 0.520 | 0.1470 | - | - | - |
| har_xa | bfirst_k2_h48_all | not_feasible | linear | 0.611 [0.547] | 0.520 | 0.1410 | - | - | - |
| raw8 | dir_vs_k1.0_h96_all | not_feasible | linear | 0.584 [0.525] | 0.500 | 0.4320 | - | - | - |
| aro24 | dir_vs_k1.0_h48_burst | not_feasible | tree | 0.569 [0.520] | 0.500 | 0.3650 | - | - | - |

## Next lever

No label clears its break-even on any input set: the ceiling is the information in the inputs; the next lever is new information (see the per-set rows for which sources moved achievable skill).
