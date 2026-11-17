# Contract: report.json (abridged schema) and card.md

```json
{
 "model_id": "nnpredict__NNP_TGT_RAW16__tgt_raw16",
 "provenance": {"commit": "…", "plan": "plan_tgt_raw16.json", "plan_sha": "…", "adapter": "nnpredict@1",
                "pass_bar": "057-v1", "seed": 1, "cost_bp": 10},
 "instrument": {"null_at_chance": {"early": true, "late": true}, "positive_control_above_chance": {"early": true, "late": true},
                "replay_agreement": {"f02": {"bars": 2880, "max_abs_diff": 0.0, "pass": true}},
                "label_agreement": 0.9993, "void_folds": [], "collapsed_folds": [],
                "artefacts": {"f02": [{"kind": "fixed_input_scaler", "shared": true, "max_centre_shift": 0.066}]},
                "short_history_folds": ["f02"], "warmup": {"f02": {"short_warmup_share": 0.33}}},
 "skill": {"<head>": {"<era>": {"fwd_ret": {"model": {"metric": "rank_ic", "value": 0.0, "ci": [0, 0]},
                                           "persistence": {}, "linear": {}, "tree": {}, "null": {},
                                           "model_minus_linear": {"value": 0.0, "ci": [0, 0]}},
                                "own_target": {}}}},
 "economic": {"<head>": {"<era>": {"deciles": [{"k": 1, "gross_bp": 0, "net_bp": 0, "n": 0}], "monotonicity": 0,
                                  "top_decile_net_bp": {"value": 0, "ci": [0, 0]}}}},
 "states": {"<head>": {"<era>": {"bbw_hi=False": {"rank_ic": {}}, "bbw_hi=True": {}, "volreg_on=False": {}, "volreg_on=True": {}}}},
 "per_pair": {}, "training_health": {"f02": {"pred_sd": 0, "collapsed": false, "loss_gap": null, "stop_epoch": null, "calib_slope": 0}},
 "verdict": {"<head>": "MODEL_PASS | MODEL_FAIL | REFUSED_INSTRUMENT"},
 "conditions": {"<head>": {"early_ci_above_chance": true, "late_ci_above_chance": true,
                           "early_beats_persistence": true, "late_beats_persistence": true,
                           "early_beats_linear": true, "late_beats_linear": true}}
}
```

`card.md` sections, in order: verdict line and what it means (eligibility only, Constitution III) → instrument
checks → skill table (model vs baselines, per era, both outcomes) → deciles (gross/net) → states → per pair →
training health → provenance. Every number with a CI shows the CI; unavailable fields say "unavailable".
