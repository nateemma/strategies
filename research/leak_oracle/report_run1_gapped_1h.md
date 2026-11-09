# 043 Degraded-oracle sweep — report

Spec: `specs/043-degraded-oracle-sweep/`. Rule: `preregistration.json` (commit `ec3b176f`), committed before any oracle backtest.

## SUMMARY

**Verdict: DONT_BUILD**. Under the pre-registered rule, BUILD would only license a separate predictor feature that must itself pass on backtest P&L. It is never adoption.

| Era | Break-even BA (magnitude, governs) | Break-even BA (flip) | Best achievable BA (predictor) | Gap |
|---|---|---|---|---|
| E0 | 0.625 | 0.636 | 0.505 (holt26) | 0.119 |
| early | 0.604 | 0.648 | 0.508 (logistic) | 0.096 |
| late | 0.655 | 0.650 | 0.505 (holt26) | 0.151 |

Net P&L is in USDT summed over the era's windows, after the backtest's 0.10%/side fee and 5 bp/side slippage (30 bp round trip). BA = balanced accuracy of the confirmation bit on candidate bars.

## Instrument checks

Overall: **OK** (read before any mid-level result).

| Era | perfect BA | perfect ≠ off | flip p=0.5 BA (5 seeds) | flip-0.5 − off net/trade, day-block 95% CI (amended) | original ±2 seed-SE check |
|---|---|---|---|---|---|
| E0 | 1.0 | True | 0.490, 0.498, 0.489, 0.501, 0.491 | +0.240 [-2.84, +3.35] (ok) | -1.481 ± 0.219 vs -1.720: pass |
| early | 1.0 | True | 0.489, 0.493, 0.493, 0.511, 0.501 | -0.242 [-2.03, +1.50] (ok) | -1.092 ± 0.045 vs -0.849: **FAIL** |
| late | 1.0 | True | 0.495, 0.496, 0.502, 0.502, 0.503 | +0.069 [-1.78, +1.91] (ok) | -0.799 ± 0.104 vs -0.868: pass |

**Amendment** (`preregistration_amend1.json`, committed before any mid-level arm ran): the original per-trade tolerance (±2 SE across the 5 seeds) FAILED in the early era. The diagnosis found the noise independent of outcome (corr(u, r) = 0.0095) and the seed SE (~0.05 USDT) blind to trade sampling noise (trade-level SE ~0.6 USDT; the five seeds thin one shared candidate set). The early gap was ~0.4 trade-level SE. The check was replaced by a day-block bootstrap CI of the difference. The verdict rule is unchanged.

- Byte identity (SC-001): Ichimoku vs Ichimoku_LO (off), 20230101-20260907: **IDENTICAL**, 2178 trades; off wrote no sink.
- Refusal (SC-002): dry-run of the perfect arm exited at startup (rc 1): `utils.LeakOracle.LeakOracleRefused: Ichimoku_LO_perfect (__init__): leak oracle 'perfect' is LOOKAHEAD and may only run in ['backtest', 'hyp`. first attempt (refusal in bot_start only) did NOT stop the bot: freqtrade wraps bot_start in strategy_safe_wrapper, which logs and continues. Fixed by refusing in __init__ (config runmode), which aborts strategy resolution.
- Liveness (SC-003), 20240101-20240401: trades {'off': 152, 'perfect': 84, 'flip_p30_s7_run1': 113, 'flip_p30_s7_run2': 113}; perfect ≠ off: True; perfect entries with bit 1: 84/84; flip same-seed identical: True.
- Reuse (SC-007): Ehlers_Ichimoku_LO (off) byte-identical to Ehlers_Ichimoku (1,395 trades, 2024-01..04, no sink); perfect differs (967 trades, all on bit-1 candidates). One new file, no instrument/harness change.
- Causality: lookahead-analysis on Ichimoku_LO (off): has_bias = False; perfect arm: REFUSED in run mode util_no_exchange (the guard holding; see causality.json).

## Break-even curve — magnitude noise

**E0** — off: 383 trades, net -658.7; B = 0.625

```
level          BA  trades  net mean    ± SE   vs off pass  -659 … +1907
flip_p50    0.494     292    -432.1    64.4   +226.6 no      ●    |                     
mag_b55     0.533     292    -217.4   120.7   +441.3 no         ● |                     
mag_b60     0.578     287     -45.4   118.1   +613.3 no           ●                     
mag_b65     0.625     280     196.6   106.5   +855.3 yes          | ●                   
mag_b70     0.677     268     510.0    89.5  +1168.8 yes          |     ●               
mag_b80     0.783     246    1096.2    60.0  +1754.9 yes          |           ●         
mag_b90     0.887     221    1531.8    19.6  +2190.5 yes          |                ●    
perfect     1.000     202    1907.1     0.0  +2565.8 yes          |                    ●
```

**early** — off: 1050 trades, net -891.1; B = 0.604

```
level          BA  trades  net mean    ± SE   vs off pass  -891 … +4306
flip_p50    0.497     792    -863.9    34.4    +27.2 no    ●    |                       
mag_b55     0.552     783    -235.6   150.2   +655.6 no        ●|                       
mag_b60     0.604     771     332.0   137.8  +1223.1 yes        | ●                     
mag_b65     0.653     752     828.3   159.5  +1719.5 yes        |   ●                   
mag_b70     0.701     731    1291.7   132.8  +2182.8 yes        |      ●                
mag_b80     0.801     668    2580.6    84.6  +3471.8 yes        |             ●         
mag_b90     0.901     598    3762.6    58.6  +4653.7 yes        |                   ●   
perfect     1.000     551    4305.7     0.0  +5196.8 yes        |                      ●
```

**late** — off: 1005 trades, net -872.1; B = 0.655

```
level          BA  trades  net mean    ± SE   vs off pass  -872 … +3349
flip_p50    0.499     729    -582.7    75.7   +289.4 no      ●   |                      
mag_b55     0.555     709    -421.5    49.2   +450.6 no       ●  |                      
mag_b60     0.606     699     -37.9    99.6   +834.2 no          ●                      
mag_b65     0.655     681     591.3    88.4  +1463.4 yes         |   ●                  
mag_b70     0.706     666    1017.4    94.2  +1889.5 yes         |      ●               
mag_b80     0.804     616    2022.6    59.0  +2894.7 yes         |            ●         
mag_b90     0.903     564    2863.1    60.6  +3735.2 yes         |                  ●   
perfect     1.000     527    3349.2     0.0  +4221.3 yes         |                     ●
```

## Break-even curve — flip noise

**E0** — off: 383 trades, net -658.7; B = 0.636

```
level          BA  trades  net mean    ± SE   vs off pass  -659 … +1907
flip_p50    0.494     292    -432.1    64.4   +226.6 no      ●    |                     
flip_p45    0.542     292    -305.1    74.9   +353.7 no        ●  |                     
flip_p40    0.588     288    -107.5    48.9   +551.2 no          ●|                     
flip_p35    0.636     284      72.0    45.5   +730.7 yes          |●                    
flip_p30    0.687     278     295.3    67.6   +954.0 yes          |  ●                  
flip_p20    0.791     262     708.9    75.9  +1367.6 yes          |       ●             
flip_p10    0.898     235    1247.3    50.2  +1906.0 yes          |             ●       
perfect     1.000     202    1907.1     0.0  +2565.8 yes          |                    ●
```

**early** — off: 1050 trades, net -891.1; B = 0.648

```
level          BA  trades  net mean    ± SE   vs off pass  -891 … +4306
flip_p50    0.497     792    -863.9    34.4    +27.2 no    ●    |                       
flip_p45    0.548     784    -481.4    69.9   +409.8 no      ●  |                       
flip_p40    0.598     774     -19.0    90.8   +872.2 no         ●                       
flip_p35    0.648     756     359.1    82.8  +1250.2 yes        | ●                     
flip_p30    0.697     739     783.9   104.0  +1675.0 yes        |   ●                   
flip_p20    0.798     698    1606.0   125.5  +2497.1 yes        |       ●               
flip_p10    0.901     638    2687.9    72.4  +3579.1 yes        |             ●         
perfect     1.000     551    4305.7     0.0  +5196.8 yes        |                      ●
```

**late** — off: 1005 trades, net -872.1; B = 0.650

```
level          BA  trades  net mean    ± SE   vs off pass  -872 … +3349
flip_p50    0.499     729    -582.7    75.7   +289.4 no      ●   |                      
flip_p45    0.549     723    -268.1    79.9   +604.0 no        ● |                      
flip_p40    0.600     716     -36.5    68.8   +835.6 no          ●                      
flip_p35    0.650     703     248.2    61.9  +1120.3 yes         |●                     
flip_p30    0.700     686     649.2   104.8  +1521.3 yes         |   ●                  
flip_p20    0.802     656    1229.2    30.5  +2101.3 yes         |       ●              
flip_p10    0.902     599    2219.3   102.9  +3091.4 yes         |              ●       
perfect     1.000     527    3349.2     0.0  +4221.3 yes         |                     ●
```

## Achievable skill (causal predictors, candidate bars)

| Predictor | E0 BA [95% CI] | early BA [95% CI] | late BA [95% CI] | pass rate (late) | small-move error share (late) |
|---|---|---|---|---|---|
| logistic | 0.497 [0.464, 0.534] | 0.508 [0.487, 0.528] | 0.502 [0.485, 0.519] | 0.216 | 0.326 |
| null | 0.511 [0.484, 0.540] | 0.484 [0.467, 0.502] | 0.515 [0.500, 0.532] | 0.142 | 0.327 |
| ar26 | 0.501 [0.499, 0.504] | 0.501 [0.499, 0.502] | 0.501 [0.499, 0.505] | 0.996 | 0.347 |
| holt26 | 0.505 [0.493, 0.517] | 0.498 [0.492, 0.505] | 0.505 [0.498, 0.512] | 0.941 | 0.349 |

Noise models' small-move (lowest |r| tercile) error share at each calibrated BA: magnitude_BA0.55 0.360, flip_BA0.55 0.330, magnitude_BA0.60 0.391, flip_BA0.60 0.328, magnitude_BA0.65 0.429, flip_BA0.65 0.327, magnitude_BA0.70 0.480, flip_BA0.70 0.326, magnitude_BA0.80 0.620, flip_BA0.80 0.327, magnitude_BA0.90 0.836, flip_BA0.90 0.335.

## Replay check (FR-014, descriptive)

| Era | logistic BA | trades | realised net | curve net at that BA | flag |
|---|---|---|---|---|---|
| E0 | 0.503 | 278 | -602.6 | -382.3 ± 77.4 | MAPPING DOES NOT HOLD |
| early | 0.511 | 466 | -102.7 | -712.8 ± 62.2 | MAPPING DOES NOT HOLD |
| late | 0.500 | 363 | -339.9 | -580.3 ± 75.4 | MAPPING DOES NOT HOLD |

Why a BA → net mapping can fail: the noise arms pass about half of the candidates, but a real predictor sets its own pass rate. So total net also scales with how many trades the predictor lets through. Per trade (5 bp net), replay vs off: E0 -2.17 vs -1.72 (pass rate 0.58); early -0.22 vs -0.85 (pass rate 0.28); late -0.94 vs -0.87 (pass rate 0.22).

## Trade counts per cell (5 bp net)

| Arm | E0 trades / net | early trades / net | late trades / net |
|---|---|---|---|
| off | 383 / -658.7 | 1050 / -891.1 | 1005 / -872.1 |
| perfect | 202 / 1907.1 | 551 / 4305.7 | 527 / 3349.2 |
| flip_p50_s1 | 287 / -413.1 | 782 / -844.0 | 748 / -473.2 |
| flip_p50_s2 | 297 / -598.1 | 803 / -943.1 | 731 / -780.6 |
| flip_p50_s3 | 296 / -204.7 | 807 / -755.6 | 715 / -356.4 |
| flip_p50_s4 | 280 / -468.2 | 783 / -843.4 | 727 / -689.8 |
| flip_p50_s5 | 300 / -476.3 | 784 / -933.5 | 724 / -613.3 |
| flip_p10_s1 | 232 / 1268.8 | 641 / 2419.3 | 608 / 2013.2 |
| flip_p10_s2 | 242 / 1094.1 | 653 / 2812.9 | 607 / 2269.2 |
| flip_p10_s3 | 237 / 1174.1 | 643 / 2654.0 | 606 / 2016.8 |
| flip_p10_s4 | 225 / 1359.8 | 634 / 2784.2 | 587 / 2573.9 |
| flip_p10_s5 | 238 / 1339.6 | 618 / 2769.2 | 589 / 2223.6 |
| flip_p20_s1 | 265 / 640.2 | 691 / 1311.4 | 659 / 1139.6 |
| flip_p20_s2 | 258 / 696.4 | 721 / 1610.7 | 666 / 1262.1 |
| flip_p20_s3 | 266 / 523.2 | 709 / 1666.1 | 661 / 1176.0 |
| flip_p20_s4 | 258 / 700.2 | 689 / 1406.2 | 653 / 1267.3 |
| flip_p20_s5 | 263 / 984.4 | 680 / 2035.6 | 640 / 1301.1 |
| flip_p30_s1 | 272 / 337.7 | 749 / 608.9 | 692 / 425.8 |
| flip_p30_s2 | 274 / 196.5 | 746 / 1030.9 | 691 / 668.7 |
| flip_p30_s3 | 285 / 262.7 | 748 / 601.7 | 679 / 1035.5 |
| flip_p30_s4 | 276 / 146.5 | 738 / 632.3 | 690 / 600.0 |
| flip_p30_s5 | 281 / 533.2 | 716 / 1045.8 | 676 / 515.8 |
| flip_p35_s1 | 281 / 68.9 | 760 / 185.0 | 707 / 91.1 |
| flip_p35_s2 | 286 / -64.2 | 764 / 372.1 | 713 / 191.5 |
| flip_p35_s3 | 288 / 68.0 | 776 / 172.9 | 705 / 457.4 |
| flip_p35_s4 | 275 / 64.1 | 744 / 456.5 | 700 / 200.5 |
| flip_p35_s5 | 290 / 223.0 | 738 / 609.1 | 692 / 300.4 |
| flip_p40_s1 | 283 / -34.3 | 766 / -307.5 | 721 / -115.3 |
| flip_p40_s2 | 296 / -175.2 | 784 / 27.7 | 731 / -152.6 |
| flip_p40_s3 | 295 / 14.5 | 795 / -116.0 | 714 / 226.4 |
| flip_p40_s4 | 273 / -257.7 | 773 / 230.1 | 712 / -27.6 |
| flip_p40_s5 | 295 / -84.8 | 751 / 70.9 | 702 / -113.3 |
| flip_p45_s1 | 285 / -202.4 | 774 / -620.9 | 733 / -358.2 |
| flip_p45_s2 | 300 / -541.0 | 792 / -597.9 | 729 / -471.9 |
| flip_p45_s3 | 298 / -113.6 | 796 / -388.3 | 715 / -2.1 |
| flip_p45_s4 | 274 / -272.3 | 780 / -253.6 | 726 / -312.2 |
| flip_p45_s5 | 303 / -396.0 | 777 / -546.2 | 711 / -195.9 |
| mag_b55_s1 | 297 / -479.2 | 787 / 187.3 | 710 / -436.4 |
| mag_b55_s2 | 289 / -190.0 | 772 / -705.5 | 712 / -503.5 |
| mag_b55_s3 | 297 / -498.9 | 807 / -95.0 | 708 / -253.0 |
| mag_b55_s4 | 292 / 109.9 | 763 / -165.0 | 700 / -529.6 |
| mag_b55_s5 | 285 / -28.9 | 785 / -399.6 | 717 / -384.9 |
| mag_b60_s1 | 298 / -344.7 | 779 / 733.2 | 701 / -178.3 |
| mag_b60_s2 | 279 / 62.9 | 757 / -131.1 | 707 / -102.3 |
| mag_b60_s3 | 293 / -296.2 | 793 / 319.6 | 706 / 160.5 |
| mag_b60_s4 | 287 / 268.0 | 749 / 342.4 | 691 / -294.6 |
| mag_b60_s5 | 279 / 83.0 | 776 / 395.7 | 692 / 225.3 |
| mag_b65_s1 | 290 / -156.4 | 751 / 1376.8 | 684 / 477.7 |
| mag_b65_s2 | 272 / 194.9 | 738 / 448.5 | 681 / 617.4 |
| mag_b65_s3 | 281 / 119.1 | 777 / 600.0 | 681 / 799.7 |
| mag_b65_s4 | 282 / 450.3 | 734 / 788.9 | 672 / 316.6 |
| mag_b65_s5 | 277 / 375.0 | 761 / 927.5 | 685 / 745.2 |
| mag_b70_s1 | 272 / 227.1 | 724 / 1742.8 | 674 / 836.4 |
| mag_b70_s2 | 261 / 463.5 | 710 / 970.8 | 659 / 1164.5 |
| mag_b70_s3 | 267 / 502.3 | 753 / 1305.8 | 671 / 1159.4 |
| mag_b70_s4 | 268 / 781.8 | 718 / 1086.2 | 652 / 742.9 |
| mag_b70_s5 | 273 / 575.4 | 751 / 1352.6 | 672 / 1183.5 |
| mag_b80_s1 | 245 / 965.6 | 671 / 2823.9 | 621 / 1826.3 |
| mag_b80_s2 | 238 / 1083.4 | 649 / 2545.2 | 613 / 2091.2 |
| mag_b80_s3 | 243 / 1015.1 | 693 / 2316.5 | 618 / 2174.1 |
| mag_b80_s4 | 249 / 1315.6 | 659 / 2684.4 | 604 / 1971.2 |
| mag_b80_s5 | 253 / 1101.3 | 669 / 2533.1 | 622 / 2050.3 |
| mag_b90_s1 | 220 / 1504.4 | 605 / 3814.5 | 573 / 2660.6 |
| mag_b90_s2 | 225 / 1539.1 | 596 / 3751.6 | 575 / 2828.0 |
| mag_b90_s3 | 214 / 1498.4 | 605 / 3548.3 | 560 / 3021.9 |
| mag_b90_s4 | 224 / 1605.1 | 594 / 3899.1 | 554 / 2941.0 |
| mag_b90_s5 | 220 / 1511.9 | 591 / 3799.5 | 560 / 2863.8 |
| replay_logistic | 278 / -602.6 | 466 / -102.7 | 363 / -339.9 |

## Caveats

- 1h data for AAVE, BCH, DOT, NEAR, ZEC starts 2024-04-28 (15m from 2021-22). Ichimoku entry_use_htf_filter=True needs 1h close/EMA200, so those pairs have NO candidates before ~2024-05 in the baseline and every arm alike. E0 runs on AVAX/LINK/LTC/SOL; early on up to 10 from mid-2024. Pre-existing data property; not changed by 043 (shared data, baseline measured on it).
- The original leaky rule predates the repo history; the standard Chikou confirmation (close[t+26] > close[t]) was re-created.
- Costs are rough (fee + 5 bp/side slippage); the 036 cost model is not open yet. 15 bp/side sensitivity is in cells.json (`net15`).
- The early/late halves are adjacent; E0 (2022) is the distant era, on 4 pairs because of the data gap above.
