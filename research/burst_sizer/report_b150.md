# 046 dymi_period burst sizer on the w_free width book — report

Rule: `preregistration.json` (commit `4dce43aa`), committed before any arm ran. PROVISIONAL: one era plus descriptive E0; the late half is not blind (045). Nothing is adopted.

## Verdict: **INSTRUMENT_FAILED** — instrument

## Instrument

- **i_neutral**: OK — `{"f00": {"hash": ["1aded104ee9bc557", "1aded104ee9bc557"], "n": [15, 15], "profit_abs_equal": true, "ok": true}, "f08": {"hash": ["9f7663211660ec5e", "9f7663211660ec5e"], "n": [92, 92], "profit_abs_equal": true, "ok": true}}`
- **ii_liveness**: OK — `{"folds_eligible": 13, "folds_burst_mult_higher": 13, "mult_by_fold": {"f01": [1.6069, 0.8581], "f02": [1.4965, 0.8501], "f03": [1.5599, 0.8169], "f04": [1.4914, 0.8289], "f05": [1.511, 0.8192], "f06": [1.4218, 0.829], "f07": [1.4839, 0.807], "f08": [1.447, 0.8111], "f09": [1.2079, 0.8336], "f11": [1.4731, 0.8271], "f12": [1.5815, 0.874], "f13": [1.3126, 0.8087], "f14": [1.5252, 0.8165]}, "burst_m`
- **iii_flag**: OK — `{"n": 970, "agreement": 1.0, "burst_share": 0.2711}`
- **iv_entries**: FAILED — `{"bs_free": {"n_arm": 970, "n_ctl": 982, "matched_share_of_ctl": 0.974542, "only_arm": 13, "only_ctl": 25, "ok": false}, "bs_placebo": {"n_arm": 982, "n_ctl": 982, "matched_share_of_ctl": 0.997963, "only_arm": 2, "only_ctl": 2, "ok": true}}`
- **v_capital**: OK — `{"bs_free": {"early": 1.0332, "late": 0.9708, "ok": true}, "bs_placebo": {"early": 0.9668, "late": 0.9698, "ok": true}}`

