# 059 forward-label discovery: summary

Source: `verdict.json` (late era read). Cells: 803; statuses: not_feasible 707, no_ceiling 94, feasible 2

## Per input set

| set | base cols | covered folds | beyond volatility | best cell (own AUC lo − break-even) | feasible | Δ own AUC vs price-only |
|---|---|---|---|---|---|---|
| aro24 | 24 | 6/6 | True | vol_up_h8_all (0.156) | 0 | -  |
| raw8 | 8 | 6/6 | True | vol_up_h8_all (0.143) | 0 | 0.005 [-0.00645, 0.0171] |
| raw8_xa | 34 | 6/6 | True | range_hit_h8_all (0.133) | 1 | 0.000 [-0.02677, 0.02839] |
| both32 | 32 | 6/6 | True | vol_up_h8_all (0.163) | 0 | 0.002 [-0.00051, 0.00571] |
| raw16 | 34 | 6/6 | True | vol_up_h8_all (0.161) | 0 | 0.002 [-0.00419, 0.00706] |
| ni_ms_vr | 25 | 6/6 | True | vol_up_h8_all (0.155) | 0 | -0.008 [-0.03212, 0.01203] |
| ni_ms_bv | 25 | 6/6 | True | vol_up_h8_all (0.154) | 0 | -0.006 [-0.02104, 0.00886] |
| ni_of_trg | 25 | 6/6 | True | vol_up_h8_all (0.168) | 0 | 0.001 [-0.00124, 0.00334] |
| ind045 | 643 | 6/6 | True | range_hit_h8_all (0.117) | 1 | 0.002 [-0.01102, 0.01566] |
| sf049 | 26 | 6/6 | True | vol_up_h8_all (0.156) | 0 | 0.002 [-0.01866, 0.02065] |
| dmd050 | 26 | 6/6 | True | vol_up_h8_all (0.144) | 0 | -0.011 [-0.0392, 0.01637] |
| np051 | 33 | 6/6 | True | bfirst_k2_h48_burst (0.019) | 0 | -0.030 [-0.0586, 0.00075] |
| depth053 | 4 | 3/6 | True | vol_up_h8_all (0.055) | 0 | -  |

## Ranked cells (top 40 by early margin)

| set | label | status | learner | own AUC [lo] | break-even | p Holm | late own | late BE | late realised |
|---|---|---|---|---|---|---|---|---|---|
| ni_of_trg | vol_up_h8_all | not_feasible | tree | 0.687 [0.668] | 0.500 | 0.0000 | 0.700 | 0.500 | -2.4 |
| both32 | vol_up_h8_all | not_feasible | tree | 0.683 [0.663] | 0.500 | 0.0000 | 0.688 | 0.500 | 17.8 |
| raw16 | vol_up_h8_all | not_feasible | tree | 0.682 [0.661] | 0.500 | 0.0000 | 0.688 | 0.500 | 16.4 |
| raw8_xa | vol_up_h8_all | not_feasible | tree | 0.682 [0.661] | 0.500 | 0.0000 | 0.685 | 0.500 | 37.4 |
| sf049 | vol_up_h8_all | not_feasible | tree | 0.676 [0.656] | 0.500 | 0.0000 | 0.688 | 0.500 | 14.8 |
| aro24 | vol_up_h8_all | not_feasible | tree | 0.676 [0.656] | 0.500 | 0.0000 | 0.685 | 0.500 | 19.5 |
| ni_ms_vr | vol_up_h8_all | not_feasible | tree | 0.676 [0.655] | 0.500 | 0.0000 | - | - | - |
| ni_ms_bv | vol_up_h8_all | not_feasible | tree | 0.677 [0.654] | 0.500 | 0.0000 | 0.688 | 0.500 | 13.9 |
| both32 | range_hit_h8_all | not_feasible | tree | 0.665 [0.648] | 0.500 | 0.0000 | 0.676 | 0.500 | 49.7 |
| ni_of_trg | range_hit_h8_all | not_feasible | tree | 0.664 [0.645] | 0.500 | 0.0000 | 0.685 | 0.500 | -24.5 |
| dmd050 | vol_up_h8_all | not_feasible | tree | 0.668 [0.644] | 0.500 | 0.0000 | - | - | - |
| raw8 | vol_up_h8_all | not_feasible | tree | 0.661 [0.643] | 0.500 | 0.0000 | 0.664 | 0.500 | 12.5 |
| raw16 | range_hit_h8_all | not_feasible | tree | 0.659 [0.641] | 0.500 | 0.0000 | 0.672 | 0.500 | 24.0 |
| ind045 | vol_up_h8_all | not_feasible | linear | 0.658 [0.638] | 0.500 | 0.0000 | 0.657 | 0.500 | -3.1 |
| sf049 | range_hit_h8_all | not_feasible | tree | 0.654 [0.636] | 0.500 | 0.0000 | - | - | - |
| raw8_xa | range_hit_h8_all | feasible | tree | 0.655 [0.633] | 0.500 | 0.0000 | 0.674 | 0.500 | 73.0 |
| aro24 | range_hit_h8_all | not_feasible | tree | 0.649 [0.630] | 0.500 | 0.0000 | 0.669 | 0.500 | -1.6 |
| ni_ms_vr | range_hit_h8_all | not_feasible | tree | 0.647 [0.626] | 0.500 | 0.0000 | - | - | - |
| raw8 | range_hit_h8_all | not_feasible | tree | 0.640 [0.625] | 0.500 | 0.0000 | 0.645 | 0.500 | 33.4 |
| ni_ms_bv | range_hit_h8_all | not_feasible | tree | 0.647 [0.624] | 0.500 | 0.0000 | 0.671 | 0.500 | 18.4 |
| dmd050 | range_hit_h8_all | not_feasible | tree | 0.641 [0.619] | 0.500 | 0.0000 | 0.658 | 0.500 | 43.6 |
| ind045 | range_hit_h8_all | feasible | tree | 0.633 [0.617] | 0.500 | 0.0000 | 0.638 | 0.500 | 59.7 |
| sf049 | range_hit_h96_all | not_feasible | tree | 0.652 [0.608] | 0.500 | 0.0000 | - | - | - |
| both32 | range_hit_h96_all | not_feasible | tree | 0.648 [0.607] | 0.500 | 0.0000 | 0.648 | 0.500 | 12.9 |
| raw16 | range_hit_h96_all | not_feasible | tree | 0.650 [0.604] | 0.500 | 0.0000 | 0.657 | 0.500 | -29.2 |
| dmd050 | range_hit_h96_all | not_feasible | tree | 0.650 [0.602] | 0.500 | 0.0000 | - | - | - |
| ni_of_trg | range_hit_h96_all | not_feasible | tree | 0.643 [0.600] | 0.500 | 0.0000 | 0.655 | 0.500 | -58.8 |
| aro24 | range_hit_h96_all | not_feasible | tree | 0.641 [0.598] | 0.500 | 0.0000 | 0.651 | 0.500 | -62.1 |
| ni_ms_vr | range_hit_h96_all | not_feasible | tree | 0.638 [0.593] | 0.500 | 0.0000 | 0.655 | 0.500 | 5.2 |
| ni_ms_bv | range_hit_h96_all | not_feasible | tree | 0.637 [0.585] | 0.500 | 0.0000 | - | - | - |
| ind045 | range_hit_h96_all | not_feasible | tree | 0.627 [0.582] | 0.500 | 0.0000 | - | - | - |
| dmd050 | bfirst_k2_h48_burst | not_feasible | tree | 0.627 [0.568] | 0.503 | 0.0000 | - | - | - |
| raw8_xa | dir_xs_h16_burst | not_feasible | tree | 0.613 [0.596] | 0.531 | 0.0000 | - | - | - |
| raw8 | range_hit_h96_all | not_feasible | tree | 0.605 [0.565] | 0.500 | 0.0000 | 0.626 | 0.500 | -21.4 |
| raw8_xa | dir_xs_h48_burst | not_feasible | tree | 0.584 [0.564] | 0.500 | 0.0000 | - | - | - |
| raw8 | cca_raw8_partial_p3 | not_feasible | tree | 0.602 [0.578] | 0.516 | 0.0000 | - | - | - |
| sf049 | bfirst_k2_h48_burst | not_feasible | tree | 0.622 [0.564] | 0.503 | 0.0000 | - | - | - |
| raw8_xa | range_hit_h96_all | not_feasible | tree | 0.610 [0.561] | 0.500 | 0.0000 | - | - | - |
| raw8 | bfirst_k2_h48_burst | not_feasible | tree | 0.628 [0.563] | 0.503 | 0.0000 | - | - | - |
| aro24 | bfirst_k2_h48_burst | not_feasible | tree | 0.621 [0.562] | 0.503 | 0.2810 | - | - | - |

## Next lever

Feasible cells exist: hand the top ones to the 058 harness as label x input cells, then arms.
