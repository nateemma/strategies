# 043 Degraded-oracle sweep — report (variant: nohtf)

**Exploratory variant `nohtf`** (preregistration_nohtf.json): the same rule, applied to `Ichimoku_LO_nohtf`. The instrument checks below that name Ichimoku_LO (byte identity, refusal, liveness, causality) were run on the base study and carry over (same mixin, one parameter changed).

Spec: `specs/043-degraded-oracle-sweep/`. Rule: `preregistration.json` (commit `ec3b176f`), committed before any oracle backtest.

## SUMMARY

**Verdict: DONT_BUILD**. Under the pre-registered rule, BUILD would only license a separate predictor feature that must itself pass on backtest P&L. It is never adoption.

| Era | Break-even BA (magnitude, governs) | Break-even BA (flip) | Best achievable BA (predictor) | Gap |
|---|---|---|---|---|
| E0 | 0.686 | 0.696 | 0.512 (logistic) | 0.174 |
| early | 0.601 | 0.649 | 0.500 (ar26) | 0.100 |
| late | 0.653 | 0.651 | 0.507 (logistic) | 0.146 |

Net P&L is in USDT summed over the era's windows, after the backtest's 0.10%/side fee and 5 bp/side slippage (30 bp round trip). BA = balanced accuracy of the confirmation bit on candidate bars.

## Instrument checks

Overall: **OK** (read before any mid-level result).

| Era | perfect BA | perfect ≠ off | flip p=0.5 BA (5 seeds) | flip-0.5 − off net/trade, day-block 95% CI (amended) | original ±2 seed-SE check |
|---|---|---|---|---|---|
| E0 | 1.0 | True | 0.507, 0.491, 0.494, 0.501, 0.493 | +0.003 [-2.07, +2.10] (ok) | -1.868 ± 0.076 vs -1.871: pass |
| early | 1.0 | True | 0.490, 0.498, 0.493, 0.511, 0.496 | -0.192 [-1.53, +1.06] (ok) | -1.266 ± 0.082 vs -1.075: **FAIL** |
| late | 1.0 | True | 0.499, 0.500, 0.505, 0.498, 0.503 | -0.055 [-1.55, +1.53] (ok) | -0.870 ± 0.112 vs -0.814: pass |

**Amendment** (`preregistration_amend1.json`, committed before any mid-level arm ran): the original per-trade tolerance (±2 SE across the 5 seeds) FAILED in the early era. The diagnosis found the noise independent of outcome (corr(u, r) = 0.0095) and the seed SE (~0.05 USDT) blind to trade sampling noise (trade-level SE ~0.6 USDT; the five seeds thin one shared candidate set). The early gap was ~0.4 trade-level SE. The check was replaced by a day-block bootstrap CI of the difference. The verdict rule is unchanged.

- Byte identity (SC-001): Ichimoku vs Ichimoku_LO (off), 20230101-20260907: **IDENTICAL**, 2178 trades; off wrote no sink.
- Refusal (SC-002): dry-run of the perfect arm exited at startup (rc 1): `utils.LeakOracle.LeakOracleRefused: Ichimoku_LO_perfect (__init__): leak oracle 'perfect' is LOOKAHEAD and may only run in ['backtest', 'hyp`. first attempt (refusal in bot_start only) did NOT stop the bot: freqtrade wraps bot_start in strategy_safe_wrapper, which logs and continues. Fixed by refusing in __init__ (config runmode), which aborts strategy resolution.
- Liveness (SC-003), 20240101-20240401: trades {'off': 152, 'perfect': 84, 'flip_p30_s7_run1': 113, 'flip_p30_s7_run2': 113}; perfect ≠ off: True; perfect entries with bit 1: 84/84; flip same-seed identical: True.
- Reuse (SC-007): Ehlers_Ichimoku_LO (off) byte-identical to Ehlers_Ichimoku (1,395 trades, 2024-01..04, no sink); perfect differs (967 trades, all on bit-1 candidates). One new file, no instrument/harness change.
- Causality: lookahead-analysis on Ichimoku_LO (off): has_bias = False; perfect arm: REFUSED in run mode util_no_exchange (the guard holding; see causality.json).

## Break-even curve — magnitude noise

**E0** — off: 951 trades, net -1779.3; B = 0.686

```
level          BA  trades  net mean    ± SE   vs off pass  -1779 … +3542
flip_p50    0.497     691   -1290.9    50.9   +488.3 no       ●     |                   
mag_b55     0.541     701    -938.3    61.1   +840.9 no        ●    |                   
mag_b60     0.588     686    -468.1   126.9  +1311.1 no           ● |                   
mag_b65     0.635     666      63.2    89.0  +1842.5 no             |●                  
mag_b70     0.686     638     635.2    63.2  +2414.4 yes            |   ●               
mag_b80     0.785     586    1969.0    60.8  +3748.2 yes            |          ●        
mag_b90     0.889     528    2910.4    36.8  +4689.7 yes            |               ●   
perfect     1.000     494    3541.9     0.0  +5321.2 yes            |                  ●
```

**early** — off: 1717 trades, net -1845.8; B = 0.601

```
level          BA  trades  net mean    ± SE   vs off pass  -1846 … +6066
flip_p50    0.498    1240   -1570.5   104.6   +275.3 no     ●     |                     
mag_b55     0.551    1234    -637.5   236.5  +1208.3 no        ●  |                     
mag_b60     0.601    1216     204.7   210.3  +2050.5 yes          ●                     
mag_b65     0.648    1184    1033.6   226.8  +2879.4 yes          |  ●                  
mag_b70     0.697    1146    1728.2   197.5  +3574.0 yes          |     ●               
mag_b80     0.797    1050    3537.1   154.3  +5382.9 yes          |           ●         
mag_b90     0.898     939    5266.9    60.4  +7112.7 yes          |                 ●   
perfect     1.000     862    6065.8     0.0  +7911.6 yes          |                    ●
```

**late** — off: 1289 trades, net -1048.8; B = 0.653

```
level          BA  trades  net mean    ± SE   vs off pass  -1049 … +4136
flip_p50    0.501     937    -813.9   103.8   +234.9 no     ●    |                      
mag_b55     0.554     911    -311.3    65.9   +737.5 no        ● |                      
mag_b60     0.604     898     182.6   116.9  +1231.4 no          |●                     
mag_b65     0.653     872     974.0   114.2  +2022.8 yes         |    ●                 
mag_b70     0.702     851    1483.1   120.7  +2531.9 yes         |       ●              
mag_b80     0.800     789    2658.8    62.0  +3707.5 yes         |             ●        
mag_b90     0.900     722    3621.1    41.1  +4669.9 yes         |                  ●   
perfect     1.000     673    4136.4     0.0  +5185.2 yes         |                     ●
```

## Break-even curve — flip noise

**E0** — off: 951 trades, net -1779.3; B = 0.696

```
level          BA  trades  net mean    ± SE   vs off pass  -1779 … +3542
flip_p50    0.497     691   -1290.9    50.9   +488.3 no       ●     |                   
flip_p45    0.547     689   -1010.7    54.8   +768.6 no        ●    |                   
flip_p40    0.595     678    -687.0    36.2  +1092.2 no          ●  |                   
flip_p35    0.644     666    -316.6    50.6  +1462.7 no            ●|                   
flip_p30    0.696     650     115.0    63.6  +1894.2 yes            |●                  
flip_p20    0.798     611    1048.6    65.6  +2827.8 yes            |     ●             
flip_p10    0.899     556    2228.1    56.7  +4007.3 yes            |           ●       
perfect     1.000     494    3541.9     0.0  +5321.2 yes            |                  ●
```

**early** — off: 1717 trades, net -1845.8; B = 0.649

```
level          BA  trades  net mean    ± SE   vs off pass  -1846 … +6066
flip_p50    0.498    1240   -1570.5   104.6   +275.3 no     ●     |                     
flip_p45    0.549    1225    -967.5   111.6   +878.3 no       ●   |                     
flip_p40    0.599    1205    -303.5   151.7  +1542.3 no         ● |                     
flip_p35    0.649    1179     262.3   111.6  +2108.1 yes          ●                     
flip_p30    0.699    1150     872.4   140.3  +2718.2 yes          |  ●                  
flip_p20    0.800    1086    2250.7   221.4  +4096.5 yes          |      ●              
flip_p10    0.900     991    3874.4   108.0  +5720.2 yes          |            ●        
perfect     1.000     862    6065.8     0.0  +7911.6 yes          |                    ●
```

**late** — off: 1289 trades, net -1048.8; B = 0.651

```
level          BA  trades  net mean    ± SE   vs off pass  -1049 … +4136
flip_p50    0.501     937    -813.9   103.8   +234.9 no     ●    |                      
flip_p45    0.551     928    -406.9   114.6   +641.9 no       ●  |                      
flip_p40    0.602     916    -105.3   116.2   +943.5 no         ●|                      
flip_p35    0.651     899     213.3    66.5  +1262.1 yes         |●                     
flip_p30    0.701     877     674.2   114.2  +1723.0 yes         |  ●                   
flip_p20    0.803     837    1496.4    58.6  +2545.2 yes         |       ●              
flip_p10    0.901     765    2673.6   143.9  +3722.3 yes         |             ●        
perfect     1.000     673    4136.4     0.0  +5185.2 yes         |                     ●
```

## Achievable skill (causal predictors, candidate bars)

| Predictor | E0 BA [95% CI] | early BA [95% CI] | late BA [95% CI] | pass rate (late) | small-move error share (late) |
|---|---|---|---|---|---|
| logistic | 0.512 [0.487, 0.536] | 0.498 [0.486, 0.512] | 0.507 [0.497, 0.517] | 0.087 | 0.334 |
| null | 0.520 [0.495, 0.543] | 0.498 [0.490, 0.507] | 0.507 [0.499, 0.515] | 0.043 | 0.331 |
| ar26 | 0.500 [0.498, 0.502] | 0.500 [0.499, 0.501] | 0.501 [0.499, 0.504] | 0.995 | 0.342 |
| holt26 | 0.506 [0.497, 0.513] | 0.496 [0.490, 0.502] | 0.506 [0.500, 0.512] | 0.935 | 0.343 |

Noise models' small-move (lowest |r| tercile) error share at each calibrated BA: magnitude_BA0.55 0.359, flip_BA0.55 0.336, magnitude_BA0.60 0.392, flip_BA0.60 0.333, magnitude_BA0.65 0.430, flip_BA0.65 0.332, magnitude_BA0.70 0.481, flip_BA0.70 0.332, magnitude_BA0.80 0.622, flip_BA0.80 0.332, magnitude_BA0.90 0.832, flip_BA0.90 0.338.

## Replay check (FR-014, descriptive)

| Era | logistic BA | trades | realised net | curve net at that BA | flag |
|---|---|---|---|---|---|
| E0 | 0.507 | 649 | -1295.4 | -1214.5 ± 53.1 | consistent |
| early | 0.499 | 358 | -181.3 | -1552.9 ± 107.1 | MAPPING DOES NOT HOLD |
| late | 0.507 | 214 | -311.5 | -760.3 ± 99.8 | MAPPING DOES NOT HOLD |

Why a BA → net mapping can fail: the noise arms pass about half of the candidates, but a real predictor sets its own pass rate. So total net also scales with how many trades the predictor lets through. Per trade (5 bp net), replay vs off: E0 -2.00 vs -1.87 (pass rate 0.54); early -0.51 vs -1.08 (pass rate 0.13); late -1.46 vs -0.81 (pass rate 0.09).

## Trade counts per cell (5 bp net)

| Arm | E0 trades / net | early trades / net | late trades / net |
|---|---|---|---|
| off | 951 / -1779.3 | 1717 / -1845.8 | 1289 / -1048.8 |
| perfect | 494 / 3541.9 | 862 / 6065.8 | 673 / 4136.4 |
| flip_p50_s1 | 687 / -1237.4 | 1247 / -1437.7 | 959 / -652.0 |
| flip_p50_s2 | 685 / -1329.9 | 1241 / -1896.5 | 935 / -1031.0 |
| flip_p50_s3 | 696 / -1135.2 | 1251 / -1739.3 | 925 / -490.5 |
| flip_p50_s4 | 689 / -1441.8 | 1227 / -1413.0 | 939 / -919.5 |
| flip_p50_s5 | 699 / -1310.3 | 1233 / -1366.0 | 925 / -976.4 |
| flip_p45_s1 | 681 / -1001.4 | 1234 / -1070.3 | 942 / -510.4 |
| flip_p45_s2 | 684 / -1172.4 | 1220 / -1214.3 | 930 / -660.7 |
| flip_p45_s3 | 702 / -830.4 | 1236 / -1075.9 | 918 / 15.6 |
| flip_p45_s4 | 676 / -1003.9 | 1222 / -564.1 | 935 / -380.2 |
| flip_p45_s5 | 701 / -1045.4 | 1214 / -912.7 | 916 / -499.0 |
| flip_p40_s1 | 675 / -659.5 | 1207 / -675.9 | 923 / -205.8 |
| flip_p40_s2 | 678 / -785.2 | 1196 / -338.2 | 928 / -218.1 |
| flip_p40_s3 | 692 / -613.8 | 1232 / -587.2 | 912 / 267.8 |
| flip_p40_s4 | 664 / -760.5 | 1204 / 17.2 | 913 / 33.3 |
| flip_p40_s5 | 683 / -616.0 | 1184 / 66.7 | 903 / -403.6 |
| flip_p35_s1 | 665 / -289.7 | 1186 / 88.3 | 903 / 88.6 |
| flip_p35_s2 | 664 / -510.9 | 1170 / 133.4 | 908 / 157.1 |
| flip_p35_s3 | 676 / -256.1 | 1214 / 109.1 | 900 / 403.8 |
| flip_p35_s4 | 657 / -304.2 | 1171 / 297.1 | 896 / 337.8 |
| flip_p35_s5 | 670 / -222.0 | 1156 / 683.8 | 890 / 79.5 |
| flip_p30_s1 | 648 / 216.9 | 1155 / 548.9 | 886 / 467.5 |
| flip_p30_s2 | 641 / -88.2 | 1146 / 963.6 | 879 / 690.9 |
| flip_p30_s3 | 661 / 246.5 | 1173 / 754.6 | 872 / 1033.9 |
| flip_p30_s4 | 647 / 23.7 | 1154 / 726.8 | 880 / 781.6 |
| flip_p30_s5 | 653 / 176.0 | 1124 / 1368.2 | 870 / 397.1 |
| flip_p20_s1 | 621 / 797.4 | 1077 / 1721.6 | 841 / 1368.1 |
| flip_p20_s2 | 595 / 1070.7 | 1092 / 2352.1 | 852 / 1439.7 |
| flip_p20_s3 | 619 / 1108.5 | 1111 / 2290.3 | 841 / 1412.6 |
| flip_p20_s4 | 607 / 1084.7 | 1084 / 1890.8 | 839 / 1576.8 |
| flip_p20_s5 | 615 / 1181.5 | 1067 / 2998.4 | 814 / 1684.7 |
| flip_p10_s1 | 556 / 2131.8 | 997 / 3559.5 | 778 / 2372.0 |
| flip_p10_s2 | 561 / 2252.5 | 1005 / 3757.1 | 769 / 2709.0 |
| flip_p10_s3 | 560 / 2134.3 | 1001 / 3827.1 | 777 / 2369.1 |
| flip_p10_s4 | 545 / 2437.0 | 985 / 4073.6 | 757 / 3141.3 |
| flip_p10_s5 | 559 / 2184.8 | 969 / 4154.6 | 745 / 2776.4 |
| mag_b55_s1 | 713 / -1095.0 | 1237 / 53.7 | 916 / -395.0 |
| mag_b55_s2 | 697 / -907.1 | 1215 / -1351.6 | 911 / -247.9 |
| mag_b55_s3 | 697 / -858.8 | 1261 / -352.2 | 902 / -108.4 |
| mag_b55_s4 | 708 / -771.0 | 1219 / -681.7 | 907 / -497.8 |
| mag_b55_s5 | 689 / -1059.8 | 1240 / -855.6 | 917 / -307.5 |
| mag_b60_s1 | 694 / -442.2 | 1221 / 776.2 | 904 / -34.5 |
| mag_b60_s2 | 673 / -154.8 | 1196 / -531.9 | 903 / 246.7 |
| mag_b60_s3 | 691 / -689.7 | 1246 / 298.3 | 902 / 410.7 |
| mag_b60_s4 | 697 / -238.1 | 1196 / 284.0 | 894 / -143.9 |
| mag_b60_s5 | 676 / -815.9 | 1219 / 197.1 | 887 / 434.2 |
| mag_b65_s1 | 672 / -109.9 | 1180 / 1784.9 | 874 / 778.0 |
| mag_b65_s2 | 656 / 233.0 | 1162 / 357.6 | 875 / 1068.3 |
| mag_b65_s3 | 667 / -11.4 | 1221 / 962.8 | 864 / 1213.1 |
| mag_b65_s4 | 677 / 315.3 | 1163 / 1064.4 | 870 / 634.4 |
| mag_b65_s5 | 660 / -110.9 | 1192 / 998.2 | 878 / 1176.3 |
| mag_b70_s1 | 644 / 567.0 | 1139 / 2370.0 | 863 / 1344.7 |
| mag_b70_s2 | 625 / 669.0 | 1115 / 1152.5 | 844 / 1642.3 |
| mag_b70_s3 | 640 / 484.8 | 1182 / 1801.1 | 848 / 1647.6 |
| mag_b70_s4 | 646 / 858.7 | 1127 / 1554.8 | 847 / 1072.0 |
| mag_b70_s5 | 636 / 596.3 | 1167 / 1762.4 | 853 / 1709.0 |
| mag_b80_s1 | 590 / 1816.5 | 1044 / 4009.1 | 792 / 2554.6 |
| mag_b80_s2 | 578 / 1998.5 | 1026 / 3189.2 | 790 / 2715.4 |
| mag_b80_s3 | 570 / 1906.1 | 1085 / 3239.3 | 787 / 2782.1 |
| mag_b80_s4 | 597 / 2181.3 | 1038 / 3743.4 | 790 / 2471.5 |
| mag_b80_s5 | 593 / 1942.3 | 1058 / 3504.8 | 787 / 2770.2 |
| mag_b90_s1 | 522 / 2868.9 | 944 / 5283.5 | 733 / 3518.3 |
| mag_b90_s2 | 527 / 2989.8 | 929 / 5238.1 | 739 / 3597.9 |
| mag_b90_s3 | 517 / 2860.6 | 958 / 5055.3 | 711 / 3768.0 |
| mag_b90_s4 | 541 / 3007.4 | 933 / 5411.4 | 716 / 3590.2 |
| mag_b90_s5 | 533 / 2825.4 | 933 / 5346.1 | 713 / 3631.0 |
| replay_logistic | 649 / -1295.4 | 358 / -181.3 | 214 / -311.5 |

## Correction

The first nohtf report (commit 4f03de61) read 8 incomplete plans (flip p30/p35, failed backtests while the exchange was unreachable) and an achievable-skill null control that rotated labels instead of the pre-registered day-block permutation. Both are fixed: the failed folds were re-run, the verdict now refuses any cell with missing windows, and the null permutes day blocks. B_flip changed (0.798 / 0.697 / 0.702 → the values above); the governing magnitude B and the verdict did not. This variant never loads 1 h data, so the backfill does not affect it.

## Caveats

- The original leaky rule predates the repo history; the standard Chikou confirmation (close[t+26] > close[t]) was re-created.
- Costs are rough (fee + 5 bp/side slippage); the 036 cost model is not open yet. 15 bp/side sensitivity is in cells.json (`net15`).
- The early/late halves are adjacent; E0 (2022) is the distant era (9 pairs with 2022 data).
