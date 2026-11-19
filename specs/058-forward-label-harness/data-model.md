# Data model: 058 forward-label feasibility harness

## LabelSpec (registry entry)
- `name` (str, unique), `kind` (`class3` SELL 0 / HOLD 1 / BUY 2 | `regression`)
- `fn` (reference to a TrainingSignals label method or harness function), `params` (dict, declared, hashed)
- `horizon` H (bars): the measured future reach from the look-ahead self-test; used for purge, fwd_ret, card horizon
- `selftest`: PASS / FAIL with measured reach; a FAIL label cannot enter a matrix

## InputSet (registry entry)
- `name` (`aro24` | `raw8` | `raw8_xa` | user-registered), `columns` (ordered), `builder` (strategy steps reference)
- `code_hash` (hash of builder source + column list): keys the frame cache

## Architecture (registry entry)
- `name`, `factory` (MLXClassifierNary subclass or ClassifierTypeMLX member)
- `sizes`: map size name (`s`, `m`, `l`) → attribute overrides (e.g. `{"v_width": 2}`); default size `m` = class defaults
- `memory_class` (for the pre-flight estimate); `excluded_reason` if unsafe

## Recipe
- `name` (`production` | `harness-v1` | variant ids), `objective` (focal | ce_weighted | ce), `class_weighting`
  (balanced | none | binary_buy), `lr`, `lr_schedule` (plateau 8 / ×0.1 / floor 1e-6), `early_stop_metric`
  (val_mcc | val_loss | val_auc_buy), `patience`, `max_epochs`, `batch_size`, `grad_clip`, `val_fraction`
- production defaults: focal (alpha from balanced weights, gamma from ratio), balanced, 1e-4, val_mcc, 20, 100, 2048, 1.0, 0.2

## Cell
- `label` (LabelSpec name + params), `inputs` (InputSet name), `window` W (bars), `arch` + `size`, `recipe`, `seed`,
  `folds` (`screen` | `all` | explicit list), `mode` (`harness` | `production`)
- `cell_hash` = sha256 of the canonical JSON of all the above + label/input code hashes + harness code version (12 hex)
- State: `planned` → `trained` (per fold: weights, timing, peak memory) → `predicted` (per fold parquet) → `carded`
  (057 report.json present for the current hash) ; any definition change → new hash (never reused)

## FoldRun (per cell × fold)
- `fold_id`, `train_rows` / `val_rows` / `test_rows` counts (after purge and window completeness), class shares,
  `scaler` (centre / scale, fitted on training rows), `epochs_run`, `best_epoch`, per-epoch curves, `pred_sd`,
  `seconds`, `peak_mem_gb`, `weights` path (in the cell run dir)

## Matrix
- `name`, committed JSON declaring the axes (labels, inputs × windows, archs × sizes, recipe, seeds, folds) and an
  explicit exclusion list; expands deterministically to cells; `status` per cell from the run dirs

## ReproductionRecord
- `target` (057 cs_tba card id), `inference_parity` (production weights → harness inference vs stored 057 predictions:
  max |diff| per fold; PASS ≤ 1e-5), `retrain_parity` (per era own / return AUC vs card, Δ, PASS ≤ 0.01; prediction
  correlation per fold; identical scored-bar set), overall PASS / FAIL, date, code version

## DiagnosisRecord
- `label`, baseline diagnostics (class shares, per-class prediction spread, curves, best epochs), `variants` (declared
  list; per variant own-AUC per era vs tree), `adopted` recipe or `none` + written reason

## PromotionDecision
- `cell_hash`, per-era conditions (return CI > .5, beats linear, beats tree, top decile net > 0), `promoted`
  (bool), `exploratory` (bool: rule committed after first read), `confirmed_all_folds` (bool / pending)
