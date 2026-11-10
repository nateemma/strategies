# 2022 loss anatomy (descriptive)

## A exit mix by era (B25 split from late)

```
                            n      sum    mean  share
era2  exit                                           
B25   other                 6    -3.27   -0.55  0.019
      stop_loss            12 -1201.81 -100.15  0.038
      take_profit         183  3309.68   18.09  0.583
      trailing_stop_loss   60 -1965.69  -32.76  0.191
      unclog               53   188.80    3.56  0.169
E0    other                 4   -20.61   -5.15  0.007
      stop_loss            16 -3228.16 -201.76  0.027
      take_profit         326  6602.70   20.25  0.542
      trailing_stop_loss  138 -5696.89  -41.28  0.229
      unclog              118   511.51    4.33  0.196
early other                 3     7.68    2.56  0.006
      take_profit         323  5742.28   17.78  0.642
      trailing_stop_loss   76 -2179.37  -28.68  0.151
      unclog              101   432.71    4.28  0.201
late  stop_loss             2  -282.08 -141.04  0.012
      take_profit          95  1502.29   15.81  0.579
      trailing_stop_loss   25  -474.23  -18.97  0.152
      unclog               42   164.82    3.92  0.256
```

## B 2022 months x exit (net5 sum)

```
exit       other  stop_loss  take_profit  trailing_stop_loss  unclog
open_date                                                           
2022-01      0.0        0.0        557.0             -1489.0    52.0
2022-02      0.0        0.0        666.0              -364.0    82.0
2022-03    -21.0        0.0        198.0               -27.0    11.0
2022-04      0.0        0.0        207.0              -287.0    16.0
2022-05      0.0    -2521.0       2603.0              -844.0   123.0
2022-06      0.0        0.0        707.0              -857.0    84.0
2022-07      0.0        0.0        184.0              -223.0    12.0
2022-08      0.0        0.0         74.0              -396.0    24.0
2022-09      0.0        0.0         85.0              -210.0    36.0
2022-10      0.0        0.0          0.0                 0.0    12.0
2022-11      0.0     -707.0       1233.0              -963.0    47.0
2022-12      0.0        0.0         89.0               -37.0    12.0
```

## C path by era x winner/loser (median MAE/MFE %, hold bars; gave-back share of losers)

```
               n   mae   mfe  hold      net
era2  loser                                
B25   False  238 -1.68  2.94  18.0  3509.11
      True    76 -9.49  0.95  96.0 -3181.41
E0    False  442 -2.07  2.79  19.5  7114.91
      True   160 -9.33  0.98  96.0 -8946.36
early False  423 -1.55  3.09  20.0  6186.47
      True    80 -7.97  1.38  96.0 -2183.17
late  False  135 -2.07  2.74  24.0  1667.35
      True    29 -7.82  1.41  96.0  -756.55
```

## C2 gave back (MFE >= 1% then lost)

```
       losers  gave_back    gb_net
era2                              
B25        76      0.461 -1687.035
E0        160      0.481 -4797.404
early      80      0.688 -1536.757
late       29      0.655  -630.745
```

## D after a losing stop / unclog exit: % move of close 16 / 96 bars later (median; share up)

```
                            n    a16     a96   up96
era2  exit                                         
B25   stop_loss            12  0.496   0.370  0.500
      trailing_stop_loss   60 -1.215   1.226  0.600
      unclog                1  1.543  -3.122  0.000
E0    stop_loss            16  1.786   3.011  0.562
      trailing_stop_loss  138 -0.204  -1.060  0.413
      unclog                3  0.017  -3.991  0.000
early trailing_stop_loss   76 -0.122  -0.560  0.447
      unclog                3  0.224   0.000  0.333
late  stop_loss             2  7.345  27.268  1.000
      trailing_stop_loss   25  0.181  -0.043  0.480
      unclog                2  0.392   2.185  1.000
```

## E entry context (median %): own / BTC return over 16 and 96 bars before entry

```
             pre16  pre96  btc16  btc96
era2  loser                            
B25   False  -4.88  -4.96  -1.44  -2.52
      True   -4.92  -3.93  -1.78  -2.12
E0    False  -5.90  -6.41  -2.49  -3.38
      True   -5.89  -6.29  -2.76  -3.31
early False  -6.14  -6.06  -1.87  -1.98
      True   -5.72  -5.43  -2.27  -2.00
late  False  -6.45  -8.03  -1.93  -3.50
      True   -5.29  -6.19  -1.28  -1.13
```

## F cascade days (>= 3 pairs lose on the same exit day)

```
                     n      sum   mean
era2  cascade_day                     
B25   False        235   656.82   2.79
      True          79  -329.12  -4.17
E0    False        400  3364.41   8.41
      True         202 -5195.86 -25.72
early False        464  4725.21  10.18
      True          39  -721.91 -18.51
late  False        133   984.29   7.40
      True          31   -73.49  -2.37
```
