# 043 Degraded-oracle sweep — report

Spec: `specs/043-degraded-oracle-sweep/`. Rule: `preregistration.json` (commit `ec3b176f`), committed before any oracle backtest.

## SUMMARY

**Verdict: DONT_BUILD**. Under the pre-registered rule, BUILD would only license a separate predictor feature that must itself pass on backtest P&L. It is never adoption.

| Era | Break-even BA (magnitude, governs) | Break-even BA (flip) | Best achievable BA (predictor) | Gap |
|---|---|---|---|---|
| E0 | 0.684 | 0.694 | 0.512 (logistic) | 0.172 |
| early | 0.602 | 0.648 | 0.501 (ar26) | 0.101 |
| late | 0.656 | 0.650 | 0.517 (logistic) | 0.139 |

Net P&L is in USDT summed over the era's windows, after the backtest's 0.10%/side fee and 5 bp/side slippage (30 bp round trip). BA = balanced accuracy of the confirmation bit on candidate bars.

## Instrument checks

Overall: **OK** (read before any mid-level result).

| Era | perfect BA | perfect ≠ off | flip p=0.5 BA (5 seeds) | flip-0.5 − off net/trade, day-block 95% CI (amended) | original ±2 seed-SE check |
|---|---|---|---|---|---|
| E0 | 1.0 | True | 0.509, 0.495, 0.490, 0.497, 0.491 | +0.238 [-2.03, +2.58] (ok) | -1.480 ± 0.180 vs -1.716: pass |
| early | 1.0 | True | 0.491, 0.493, 0.490, 0.509, 0.499 | -0.113 [-1.70, +1.50] (ok) | -1.241 ± 0.089 vs -1.129: pass |
| late | 1.0 | True | 0.495, 0.495, 0.501, 0.501, 0.502 | +0.089 [-1.74, +1.89] (ok) | -0.770 ± 0.103 vs -0.860: pass |

**Amendment** (`preregistration_amend1.json`, committed before any mid-level arm ran): the original per-trade tolerance (±2 SE across the 5 seeds) FAILED in the early era. The diagnosis found the noise independent of outcome (corr(u, r) = 0.0095) and the seed SE (~0.05 USDT) blind to trade sampling noise (trade-level SE ~0.6 USDT; the five seeds thin one shared candidate set). The early gap was ~0.4 trade-level SE. The check was replaced by a day-block bootstrap CI of the difference. The verdict rule is unchanged.

- Byte identity (SC-001): Ichimoku vs Ichimoku_LO (off), 20230101-20260907: **IDENTICAL**, 2178 trades; off wrote no sink.
- Refusal (SC-002): dry-run of the perfect arm exited at startup (rc 1): `utils.LeakOracle.LeakOracleRefused: Ichimoku_LO_perfect (__init__): leak oracle 'perfect' is LOOKAHEAD and may only run in ['backtest', 'hyp`. first attempt (refusal in bot_start only) did NOT stop the bot: freqtrade wraps bot_start in strategy_safe_wrapper, which logs and continues. Fixed by refusing in __init__ (config runmode), which aborts strategy resolution.
- Liveness (SC-003), 20240101-20240401: trades {'off': 152, 'perfect': 84, 'flip_p30_s7_run1': 113, 'flip_p30_s7_run2': 113}; perfect ≠ off: True; perfect entries with bit 1: 84/84; flip same-seed identical: True.
- Reuse (SC-007): Ehlers_Ichimoku_LO (off) byte-identical to Ehlers_Ichimoku (1,395 trades, 2024-01..04, no sink); perfect differs (967 trades, all on bit-1 candidates). One new file, no instrument/harness change.
- Causality: lookahead-analysis on Ichimoku_LO (off): has_bias = False; perfect arm: REFUSED in run mode util_no_exchange (the guard holding; see causality.json).

## Break-even curve — magnitude noise

**E0** — off: 672 trades, net -1153.0; B = 0.684

```
level          BA  trades  net mean    ± SE   vs off pass  -1153 … +2641
flip_p50    0.496     494    -730.1    86.5   +423.0 no       ●     |                   
mag_b55     0.540     501    -497.7    90.0   +655.4 no         ●   |                   
mag_b60     0.585     492    -165.5    88.6   +987.5 no           ● |                   
mag_b65     0.633     479     164.8    83.1  +1317.9 no             |●                  
mag_b70     0.684     458     622.1    83.5  +1775.2 yes            |   ●               
mag_b80     0.786     418    1561.2    87.2  +2714.3 yes            |          ●        
mag_b90     0.891     381    2226.2    37.2  +3379.3 yes            |               ●   
perfect     1.000     357    2641.0     0.0  +3794.0 yes            |                  ●
```

**early** — off: 1367 trades, net -1542.7; B = 0.602

```
level          BA  trades  net mean    ± SE   vs off pass  -1543 … +5103
flip_p50    0.496    1000   -1242.1    91.5   +300.6 no     ●    |                      
mag_b55     0.551     993    -544.6   194.6   +998.1 no        ● |                      
mag_b60     0.602     977     177.0   187.4  +1719.7 yes         |●                     
mag_b65     0.649     954     872.1   200.3  +2414.8 yes         |   ●                  
mag_b70     0.698     924    1470.6   170.3  +3013.4 yes         |      ●               
mag_b80     0.798     846    3016.9   133.8  +4559.6 yes         |            ●         
mag_b90     0.899     755    4490.4    48.8  +6033.1 yes         |                  ●   
perfect     1.000     692    5103.0     0.0  +6645.7 yes         |                     ●
```

**late** — off: 1015 trades, net -872.6; B = 0.656

```
level          BA  trades  net mean    ± SE   vs off pass  -873 … +3402
flip_p50    0.499     736    -567.0    75.7   +305.6 no      ●   |                      
mag_b55     0.555     717    -378.7    50.8   +493.9 no       ●  |                      
mag_b60     0.606     707       9.9   104.5   +882.5 no          ●                      
mag_b65     0.656     687     631.9    95.1  +1504.6 yes         |   ●                  
mag_b70     0.706     672    1055.8    98.4  +1928.4 yes         |      ●               
mag_b80     0.805     621    2068.3    61.4  +2940.9 yes         |            ●         
mag_b90     0.903     570    2913.8    58.1  +3786.5 yes         |                  ●   
perfect     1.000     534    3402.0     0.0  +4274.6 yes         |                     ●
```

## Break-even curve — flip noise

**E0** — off: 672 trades, net -1153.0; B = 0.694

```
level          BA  trades  net mean    ± SE   vs off pass  -1153 … +2641
flip_p50    0.496     494    -730.1    86.5   +423.0 no       ●     |                   
flip_p45    0.547     493    -527.1    73.0   +626.0 no         ●   |                   
flip_p40    0.594     487    -257.2    38.2   +895.8 no           ● |                   
flip_p35    0.645     480      10.3    26.4  +1163.4 no             ●                   
flip_p30    0.694     468     320.7    42.2  +1473.7 yes            | ●                 
flip_p20    0.796     442     891.1    67.8  +2044.1 yes            |     ●             
flip_p10    0.898     403    1692.0    60.8  +2845.0 yes            |           ●       
perfect     1.000     357    2641.0     0.0  +3794.0 yes            |                  ●
```

**early** — off: 1367 trades, net -1542.7; B = 0.648

```
level          BA  trades  net mean    ± SE   vs off pass  -1543 … +5103
flip_p50    0.496    1000   -1242.1    91.5   +300.6 no     ●    |                      
flip_p45    0.547     989    -781.1    83.9   +761.6 no       ●  |                      
flip_p40    0.597     972    -214.2   124.7  +1328.6 no          ●                      
flip_p35    0.648     950     274.6   107.7  +1817.3 yes         | ●                    
flip_p30    0.697     925     770.1   134.4  +2312.9 yes         |   ●                  
flip_p20    0.798     871    1951.0   193.5  +3493.7 yes         |        ●             
flip_p10    0.901     796    3272.0   100.9  +4814.7 yes         |             ●        
perfect     1.000     692    5103.0     0.0  +6645.7 yes         |                     ●
```

**late** — off: 1015 trades, net -872.6; B = 0.650

```
level          BA  trades  net mean    ± SE   vs off pass  -873 … +3402
flip_p50    0.499     736    -567.0    75.7   +305.6 no      ●   |                      
flip_p45    0.549     729    -254.9    82.0   +617.7 no        ● |                      
flip_p40    0.601     723     -17.5    71.5   +855.1 no          ●                      
flip_p35    0.650     711     278.7    52.9  +1151.3 yes         | ●                    
flip_p30    0.700     693     690.9   103.6  +1563.6 yes         |   ●                  
flip_p20    0.802     662    1274.4    38.9  +2147.1 yes         |       ●              
flip_p10    0.902     605    2261.1   106.5  +3133.8 yes         |              ●       
perfect     1.000     534    3402.0     0.0  +4274.6 yes         |                     ●
```

## Achievable skill (causal predictors, candidate bars)

| Predictor | E0 BA [95% CI] | early BA [95% CI] | late BA [95% CI] | pass rate (late) | small-move error share (late) |
|---|---|---|---|---|---|
| logistic | 0.512 [0.487, 0.536] | 0.498 [0.479, 0.518] | 0.517 [0.501, 0.535] | 0.192 | 0.336 |
| null | 0.495 [0.470, 0.518] | 0.497 [0.485, 0.510] | 0.504 [0.492, 0.515] | 0.089 | 0.321 |
| ar26 | 0.499 [0.497, 0.502] | 0.501 [0.499, 0.502] | 0.501 [0.499, 0.504] | 0.997 | 0.347 |
| holt26 | 0.505 [0.498, 0.514] | 0.496 [0.490, 0.502] | 0.504 [0.498, 0.511] | 0.941 | 0.347 |

Noise models' small-move (lowest |r| tercile) error share at each calibrated BA: magnitude_BA0.55 0.356, flip_BA0.55 0.332, magnitude_BA0.60 0.388, flip_BA0.60 0.331, magnitude_BA0.65 0.426, flip_BA0.65 0.331, magnitude_BA0.70 0.477, flip_BA0.70 0.330, magnitude_BA0.80 0.620, flip_BA0.80 0.329, magnitude_BA0.90 0.832, flip_BA0.90 0.338.

## Replay check (FR-014, descriptive)

| Era | logistic BA | trades | realised net | curve net at that BA | flag |
|---|---|---|---|---|---|
| E0 | 0.517 | 505 | -752.6 | -620.7 ± 88.1 | consistent |
| early | 0.500 | 426 | -771.1 | -1193.3 ± 98.7 | MAPPING DOES NOT HOLD |
| late | 0.515 | 290 | -338.8 | -511.4 ± 68.4 | MAPPING DOES NOT HOLD |

Why a BA → net mapping can fail: the noise arms pass about half of the candidates, but a real predictor sets its own pass rate. So total net also scales with how many trades the predictor lets through. Per trade (5 bp net), replay vs off: E0 -1.49 vs -1.72 (pass rate 0.63); early -1.81 vs -1.13 (pass rate 0.22); late -1.17 vs -0.86 (pass rate 0.19).

## Trade counts per cell (5 bp net)

| Arm | E0 trades / net | early trades / net | late trades / net |
|---|---|---|---|
| off | 672 / -1153.0 | 1367 / -1542.7 | 1015 / -872.6 |
| perfect | 357 / 2641.0 | 692 / 5103.0 | 534 / 3402.0 |
| flip_p50_s1 | 495 / -585.5 | 996 / -1055.4 | 757 / -468.5 |
| flip_p50_s2 | 491 / -656.4 | 1001 / -1513.0 | 736 / -759.1 |
| flip_p50_s3 | 504 / -538.0 | 1014 / -1374.7 | 721 / -334.3 |
| flip_p50_s4 | 483 / -902.0 | 994 / -1228.4 | 736 / -682.8 |
| flip_p50_s5 | 498 / -968.4 | 996 / -1039.0 | 730 / -590.2 |
| flip_p10_s1 | 401 / 1651.6 | 796 / 2914.9 | 613 / 2033.7 |
| flip_p10_s2 | 408 / 1827.8 | 813 / 3191.3 | 613 / 2342.8 |
| flip_p10_s3 | 408 / 1487.6 | 799 / 3360.0 | 609 / 2046.4 |
| flip_p10_s4 | 394 / 1801.9 | 793 / 3463.6 | 592 / 2610.9 |
| flip_p10_s5 | 405 / 1691.0 | 780 / 3430.0 | 597 / 2272.0 |
| flip_p20_s1 | 446 / 736.2 | 860 / 1420.9 | 666 / 1157.4 |
| flip_p20_s2 | 430 / 1062.5 | 885 / 2020.0 | 673 / 1349.6 |
| flip_p20_s3 | 449 / 749.6 | 888 / 2048.0 | 665 / 1208.5 |
| flip_p20_s4 | 446 / 880.3 | 868 / 1693.0 | 659 / 1308.4 |
| flip_p20_s5 | 441 / 1026.7 | 856 / 2573.1 | 646 / 1348.3 |
| flip_p30_s1 | 461 / 353.4 | 927 / 487.1 | 701 / 466.2 |
| flip_p30_s2 | 464 / 275.6 | 923 / 891.1 | 698 / 737.9 |
| flip_p30_s3 | 477 / 364.5 | 939 / 664.4 | 685 / 1062.1 |
| flip_p30_s4 | 468 / 182.1 | 930 / 572.8 | 697 / 647.5 |
| flip_p30_s5 | 469 / 427.7 | 904 / 1235.4 | 682 / 541.1 |
| flip_p35_s1 | 480 / 25.0 | 953 / 193.8 | 716 / 139.9 |
| flip_p35_s2 | 484 / -78.6 | 944 / 170.2 | 720 / 244.8 |
| flip_p35_s3 | 487 / -7.9 | 980 / 57.9 | 710 / 457.7 |
| flip_p35_s4 | 468 / 31.7 | 939 / 266.9 | 708 / 233.5 |
| flip_p35_s5 | 482 / 81.5 | 933 / 683.9 | 699 / 317.5 |
| flip_p40_s1 | 483 / -137.6 | 967 / -382.2 | 730 / -102.0 |
| flip_p40_s2 | 491 / -278.9 | 965 / -267.8 | 737 / -130.1 |
| flip_p40_s3 | 500 / -205.3 | 1000 / -548.9 | 721 / 257.7 |
| flip_p40_s4 | 467 / -316.5 | 972 / -16.5 | 719 / -13.5 |
| flip_p40_s5 | 492 / -347.8 | 955 / 144.7 | 708 / -99.7 |
| flip_p45_s1 | 491 / -374.5 | 985 / -755.4 | 742 / -346.8 |
| flip_p45_s2 | 495 / -626.0 | 981 / -1034.8 | 734 / -451.9 |
| flip_p45_s3 | 507 / -389.7 | 1004 / -892.6 | 722 / 28.6 |
| flip_p45_s4 | 472 / -487.7 | 990 / -557.3 | 733 / -310.3 |
| flip_p45_s5 | 501 / -757.3 | 983 / -665.4 | 716 / -194.2 |
| mag_b55_s1 | 514 / -660.0 | 994 / 19.3 | 721 / -402.8 |
| mag_b55_s2 | 497 / -431.8 | 980 / -1126.8 | 719 / -455.1 |
| mag_b55_s3 | 497 / -731.6 | 1020 / -332.9 | 713 / -213.2 |
| mag_b55_s4 | 504 / -227.8 | 976 / -506.0 | 708 / -499.9 |
| mag_b55_s5 | 493 / -437.0 | 993 / -776.7 | 724 / -322.5 |
| mag_b60_s1 | 504 / -239.9 | 980 / 675.0 | 711 / -133.7 |
| mag_b60_s2 | 482 / -31.8 | 964 / -481.4 | 713 / -48.8 |
| mag_b60_s3 | 496 / -403.9 | 1006 / 207.7 | 711 / 211.8 |
| mag_b60_s4 | 494 / 98.1 | 956 / 317.3 | 699 / -266.9 |
| mag_b60_s5 | 483 / -250.1 | 981 / 166.1 | 700 / 287.1 |
| mag_b65_s1 | 489 / -35.7 | 949 / 1563.6 | 692 / 507.6 |
| mag_b65_s2 | 470 / 206.3 | 938 / 310.6 | 687 / 657.0 |
| mag_b65_s3 | 483 / -2.5 | 985 / 786.1 | 685 / 831.4 |
| mag_b65_s4 | 483 / 414.7 | 937 / 840.6 | 679 / 336.8 |
| mag_b65_s5 | 472 / 241.4 | 960 / 859.4 | 692 / 826.9 |
| mag_b70_s1 | 466 / 480.1 | 915 / 2038.5 | 681 / 875.0 |
| mag_b70_s2 | 449 / 549.2 | 897 / 1026.7 | 664 / 1202.1 |
| mag_b70_s3 | 463 / 490.8 | 955 / 1587.3 | 676 / 1191.7 |
| mag_b70_s4 | 459 / 930.8 | 908 / 1256.1 | 659 / 764.3 |
| mag_b70_s5 | 453 / 659.8 | 945 / 1444.5 | 679 / 1246.0 |
| mag_b80_s1 | 423 / 1381.4 | 842 / 3479.5 | 627 / 1864.2 |
| mag_b80_s2 | 409 / 1510.7 | 820 / 2798.0 | 618 / 2152.0 |
| mag_b80_s3 | 415 / 1498.3 | 876 / 2837.7 | 624 / 2207.6 |
| mag_b80_s4 | 420 / 1895.1 | 837 / 3160.5 | 610 / 1998.9 |
| mag_b80_s5 | 425 / 1520.6 | 856 / 2808.7 | 628 / 2118.7 |
| mag_b90_s1 | 379 / 2220.7 | 757 / 4572.0 | 580 / 2713.4 |
| mag_b90_s2 | 387 / 2154.1 | 747 / 4501.8 | 581 / 2885.6 |
| mag_b90_s3 | 374 / 2245.3 | 770 / 4300.7 | 565 / 3065.3 |
| mag_b90_s4 | 384 / 2356.4 | 747 / 4548.9 | 560 / 2968.7 |
| mag_b90_s5 | 379 / 2154.6 | 754 / 4528.4 | 566 / 2936.1 |
| replay_logistic | 505 / -752.6 | 426 / -771.1 | 290 / -338.8 |

## Data amendment 2: re-run on backfilled 1 h data

`preregistration_amend2_data.json`: the first run used 1 h data that started 2024-04-28 for AAVE, BCH, DOT, NEAR and ZEC, so the 1 h trend filter dropped those pairs before then (E0 had 4 pairs). The 1 h and 4 h data were backfilled and the whole base study re-run under the same rule and calibration. The first run's verdict is kept in `results/verdict_run1_gapped_1h.json`.

| Era | B magnitude run 1 → run 2 | B flip run 1 → run 2 | A best run 1 → run 2 |
|---|---|---|---|
| E0 | 0.625 → 0.684 | 0.636 → 0.694 | 0.505 → 0.512 |
| early | 0.604 → 0.602 | 0.648 → 0.648 | 0.508 → 0.501 |
| late | 0.655 → 0.656 | 0.650 → 0.650 | 0.505 → 0.517 |

Verdict run 1: DONT_BUILD; run 2: DONT_BUILD.

## Caveats

- The original leaky rule predates the repo history; the standard Chikou confirmation (close[t+26] > close[t]) was re-created.
- Costs are rough (fee + 5 bp/side slippage); the 036 cost model is not open yet. 15 bp/side sensitivity is in cells.json (`net15`).
- The early/late halves are adjacent; E0 (2022) is the distant era (9 pairs with 2022 data).
