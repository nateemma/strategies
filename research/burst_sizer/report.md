# 046 dymi_period burst sizer on the w_free width book — report

Rule: `preregistration.json` (commit `1e212833`), committed before any arm ran. PROVISIONAL: one era plus descriptive E0; the late half is not blind (045). Nothing is adopted.

## Verdict: **INSTRUMENT_FAILED** — instrument

## Instrument

- **i_neutral**: OK — `{"f00": {"hash": ["3e52ce3b8daea300", "3e52ce3b8daea300"], "n": [15, 15], "profit_abs_equal": true, "ok": true}, "f08": {"hash": ["766a8756ab9fcc9d", "766a8756ab9fcc9d"], "n": [92, 92], "profit_abs_equal": true, "ok": true}}`
- **ii_liveness**: FAILED — `{"folds_with_both": 15, "folds_burst_stake_higher": 13, "stake_ratio_by_fold": {"f00": 1.2821, "f01": 2.5699, "f02": 2.7388, "f03": 1.9442, "f04": 2.078, "f05": 2.2372, "f06": 1.6653, "f07": 1.9812, "f08": 1.8869, "f09": 0.6092, "f10": 0.4363, "f11": 1.7767, "f12": 2.0314, "f13": 1.7577, "f14": 2.816}, "untagged": 0}`
- **iii_flag**: OK — `{"n": 979, "agreement": 1.0, "burst_share": 0.2758}`
- **iv_entries**: OK — `{"bs_free": {"n_arm": 979, "n_ctl": 981, "matched_share_of_ctl": 0.993884, "only_arm": 4, "only_ctl": 6, "ok": true}, "bs_placebo": {"n_arm": 981, "n_ctl": 981, "matched_share_of_ctl": 0.998981, "only_arm": 1, "only_ctl": 1, "ok": true}}`
- **v_capital**: OK — `{"bs_free": {"early": 1.0496, "late": 1.0086, "ok": true}, "bs_placebo": {"early": 0.9757, "late": 0.9579, "ok": true}}`

