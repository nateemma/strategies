# 073 T015: 059 screen, Kraken vs binance.us

Common input sets: aro24, har, har_xa, raw8, raw8_xa; 309 cells. Descriptive only (Principle III).

## Status cross-tab (binance.us -> Kraken)

| binance.us -> Kraken | cells |
|---|---|
| absent -> incomplete | 7 |
| absent -> no_ceiling | 1 |
| feasible -> not_feasible | 1 |
| no_ceiling -> no_ceiling | 18 |
| no_ceiling -> not_feasible | 13 |
| not_feasible -> no_ceiling | 3 |
| not_feasible -> not_feasible | 266 |

## Early pass on both (7)

- aro24/range_hit_h8_all
- aro24/vol_up_h8_all
- har/vol_up_h8_all
- raw8/range_hit_h8_all
- raw8/vol_up_h8_all
- raw8_xa/range_hit_h8_all
- raw8_xa/vol_up_h8_all

## Early pass on binance.us only (4)

- aro24/range_hit_h96_all
- har_xa/vol_up_h8_all
- raw8/dir_abs_h16_burst
- raw8/range_hit_h96_all

## Early pass on Kraken only (6)

- aro24/range_hit_h16_all
- aro24/vol_up_h16_all
- har/range_hit_h8_all
- har/vol_up_h16_all
- raw8/vol_up_h16_all
- raw8_xa/range_hit_h16_all

## Late confirmed

- binanceus: raw8_xa/range_hit_h8_all
- kraken: none

## Cells that pass early on either venue

| set | label | bus status | krk status | bus ach | krk ach | BE bus/krk | bus real | krk real | bus late AUC | krk late AUC | bus late real | krk late real |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aro24 | range_hit_h16_all | no_ceiling | not_feasible | - | 0.632 | -/0.500 | - | 61.7 | - | 0.658 | - | -24.2 |
| aro24 | range_hit_h8_all | not_feasible | not_feasible | 0.649 | 0.662 | 0.500/0.500 | 56.4 | 76.7 | 0.669 | 0.683 | -1.6 | -3.6 |
| aro24 | range_hit_h96_all | not_feasible | not_feasible | 0.641 | 0.630 | 0.500/0.500 | 40.6 | 22.6 | 0.651 | - | -62.1 | - |
| aro24 | vol_up_h16_all | no_ceiling | not_feasible | - | 0.673 | -/0.500 | - | 58.0 | - | 0.682 | - | -14.7 |
| aro24 | vol_up_h8_all | not_feasible | not_feasible | 0.676 | 0.690 | 0.500/0.500 | 57.0 | 56.2 | 0.685 | 0.697 | 19.5 | -5.1 |
| har | range_hit_h8_all | not_feasible | not_feasible | 0.662 | 0.672 | 0.500/0.500 | 34.5 | 59.3 | - | 0.683 | - | -2.1 |
| har | vol_up_h16_all | no_ceiling | not_feasible | - | 0.679 | -/0.500 | - | 73.8 | - | 0.695 | - | -26.3 |
| har | vol_up_h8_all | not_feasible | not_feasible | 0.676 | 0.691 | 0.500/0.500 | 42.9 | 60.4 | 0.690 | 0.702 | 27.4 | 16.9 |
| har_xa | vol_up_h8_all | not_feasible | not_feasible | 0.694 | 0.707 | 0.500/0.500 | 55.9 | 56.3 | 0.704 | - | 70.9 | - |
| raw8 | dir_abs_h16_burst | not_feasible | not_feasible | 0.576 | 0.560 | 0.517/0.510 | 15.2 | 9.1 | 0.544 | - | -4.9 | - |
| raw8 | range_hit_h8_all | not_feasible | not_feasible | 0.640 | 0.665 | 0.500/0.500 | 50.9 | 45.0 | 0.645 | 0.676 | 33.4 | -1.9 |
| raw8 | range_hit_h96_all | not_feasible | not_feasible | 0.605 | 0.625 | 0.500/0.500 | 49.5 | 8.1 | 0.626 | - | -21.4 | - |
| raw8 | vol_up_h16_all | no_ceiling | not_feasible | - | 0.665 | -/0.500 | - | 49.1 | - | 0.671 | - | 11.2 |
| raw8 | vol_up_h8_all | not_feasible | not_feasible | 0.661 | 0.678 | 0.500/0.500 | 46.3 | 42.6 | 0.664 | 0.685 | 12.5 | -4.7 |
| raw8_xa | range_hit_h16_all | no_ceiling | not_feasible | - | 0.640 | -/0.500 | - | 56.9 | - | 0.672 | - | 11.8 |
| raw8_xa | range_hit_h8_all | feasible | not_feasible | 0.655 | 0.671 | 0.500/0.500 | 52.9 | 46.6 | 0.674 | 0.695 | 73.0 | 33.7 |
| raw8_xa | vol_up_h8_all | not_feasible | not_feasible | 0.682 | 0.692 | 0.500/0.500 | 65.4 | 56.1 | 0.685 | 0.704 | 37.4 | 59.6 |
