# 046 dymi_period burst sizer on the w_free width book — report

Rule: `preregistration.json` (commit `bf44c2c3`), committed before any arm ran. PROVISIONAL: one era plus descriptive E0; the late half is not blind (045). Nothing is adopted.

## Verdict: **PASS**

## Instrument

- **i_neutral**: OK — `{"f00": {"hash": ["1aded104ee9bc557", "1aded104ee9bc557"], "n": [15, 15], "profit_abs_equal": true, "ok": true}, "f08": {"hash": ["9f7663211660ec5e", "9f7663211660ec5e"], "n": [92, 92], "profit_abs_equal": true, "ok": true}}`
- **ii_liveness**: OK — `{"folds_eligible": 13, "folds_burst_mult_higher": 13, "mult_by_fold": {"f01": [1.6069, 0.8581], "f02": [1.4965, 0.8501], "f03": [1.5599, 0.8234], "f04": [1.5041, 0.8281], "f05": [1.5248, 0.8192], "f06": [1.4474, 0.8301], "f07": [1.4839, 0.8085], "f08": [1.447, 0.8111], "f09": [1.2079, 0.8336], "f11": [1.4662, 0.8267], "f12": [1.5815, 0.874], "f13": [1.3126, 0.8087], "f14": [1.5252, 0.8165]}, "burs`
- **iii_flag**: OK — `{"n": 982, "agreement": 1.0, "burst_share": 0.279}`
- **iv_entries**: OK — `{"bs_free": {"n_arm": 982, "n_ctl": 982, "matched_share_of_ctl": 0.998982, "only_arm": 1, "only_ctl": 1, "ok": true}, "bs_placebo": {"n_arm": 982, "n_ctl": 982, "matched_share_of_ctl": 0.998982, "only_arm": 1, "only_ctl": 1, "ok": true}}`
- **v_capital**: OK — `{"bs_free": {"early": 1.0416, "late": 0.9751, "ok": true}, "bs_placebo": {"early": 0.9688, "late": 0.9698, "ok": true}}`

## Sizer vs w_free (15 folds)

| arm | pp | control pp | early gain | late gain | paired | delta pp | p | Sharpe | maxDD |
|---|---|---|---|---|---|---|---|---|---|
| bs_free_b150w vs w_free_b150w | 59.89 | 47.89 | +5.55 | +6.45 | IMPROVED | +11.99 | 0.0003 | IMPROVED | UNCHANGED |
| bs_placebo_b150w vs w_free_b150w | 45.97 | 47.89 | -0.66 | -1.27 | UNCHANGED | -1.93 | 0.5384 | UNCHANGED | UNCHANGED |

E0 (2022, Y22 book): bs_free_y22 -3.848 pp vs w_free_y22 -13.658 pp, delta 9.81 (trades [602, 602]).

## Per arm and half

| arm | half | trades | profit_abs | net15 | burst_share | burst_per_trade | calm_per_trade | burst_ret_bp | calm_ret_bp | stake_ratio_burst_calm | mean_stake_vs_ref | burst_realised_mult |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w_free_b150w | early | 504 | 1045.35 | 825.76 | 0.312 | 3.13 | 1.6 | 213.2 | 111.1 | 1.027 | 1.0 | – |
| w_free_b150w | late | 478 | 151.93 | -54.64 | 0.245 | 1.83 | -0.17 | 120.4 | -10.6 | 1.028 | 1.0 | – |
| bs_free_b150w | early | 504 | 1183.96 | 955.22 | 0.312 | 4.64 | 1.31 | 213.2 | 111.1 | 1.916 | 1.0416 | 1.518 |
| bs_free_b150w | late | 478 | 313.19 | 111.76 | 0.245 | 3.04 | -0.12 | 120.4 | -10.0 | 1.82 | 0.9751 | 1.439 |
| bs_placebo_b150w | early | 504 | 1028.86 | 816.12 | 0.248 | 3.19 | 1.66 | 150.2 | 140.5 | 1.78 | 0.9688 | 1.431 |
| bs_placebo_b150w | late | 478 | 120.26 | -80.07 | 0.249 | -0.19 | 0.4 | -14.8 | 34.1 | 1.773 | 0.9698 | 1.414 |
| w_free_y22_b150w | E0 | 602 | -341.45 | -606.22 | 0.244 | 1.43 | -1.21 | 98.1 | -79.3 | 1.005 | 1.0 | – |
| bs_free_y22_b150w | E0 | 602 | -96.2 | -358.2 | 0.244 | 2.3 | -0.96 | 98.1 | -79.3 | 1.887 | 0.9896 | 1.52 |

`burst/calm` on w_free and w_free_y22 come from the 037 cache flag (those arms carry no burst tag), so the control's columns show the offline split. `burst_realised_mult` = mean of the burst trades' stake ÷ w_free's stake on the same trade (intended 2/(1+s) ≈ 1.58). `*_ret_bp` = mean profit ratio per trade (bp): the per-stake view, since the liquidity cap already gives burst trades ~1.2-1.3x the stake on w_free.

## Orthogonality (w_free's trades)

- Spearman(burst, atr_pct_roll) = -0.148 (n 982)
- Spearman(burst, ARO agree) = +0.190 (n 978 trades matched to cs_free)

## Shares

Expanding burst share per fold: 0.244, 0.245, 0.260, 0.262, 0.260, 0.263, 0.272, 0.275, 0.275, 0.267, 0.264, 0.264, 0.265, 0.264, 0.266; pooled w_free 0.279307; E0 fixed 0.25.

## Caveats

- Costs are the backtest fee + liquidity cap; 15 bp/side is shown as net15. The 036 cost model is not open.
- E0 runs on Y22 weights trained after 2022 (exits use them); the width-book entries and the burst are model-free.
- The late half is not blind: 045 read the offline split on these trades.
