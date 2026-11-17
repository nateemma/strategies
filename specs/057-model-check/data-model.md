# Data Model: 057 model check

All tables are per model under test, stored under `research/model_check/runs/<MODEL_ID>/`.
`MODEL_ID` = adapter name + model class + plan name (e.g. `nnpredict__NNP_TGT_RAW16__tgt_raw16`).

## ModelSpec (from the adapter; read-only to the core)

| Field | Meaning | Rule |
|---|---|---|
| `family` | adapter name (`nnpredict`, `nnnc`, `nnmt`, user's) | registered in the adapter registry |
| `model_class`, `plan` | the base class and the fold plan it was trained under | plan must exist and validate |
| `task` | `regression` or `classification` | classification needs `traded_class` |
| `horizon` | label look-ahead in bars (h) | integer ≥ 1; sets the purge gap and the forward return |
| `heads` | output columns to check (one for single-output models; one per head for NNMT) | each head is checked as its own model |
| `input_columns` | the model's own inputs, in order | baselines fit on these, at the signal bar |
| `label(df) -> array` | the model's own training target, via the model class's label method | must match training on ≥ 99.5% of bars |
| `training_records(fold)` | per-epoch loss / stop epoch if saved, else `None` | absent fields → "unavailable" |
| `warmup(fold)` | inference warm-up bars and the causal normaliser window | drives warm-up parity (FR-016b) |
| `scaler_provenance(fold)` | every fitted scaler on the inputs: file, hash, columns, fit span if recorded | from the fold's model manifest |
| `seeds` | other plans that are the same model under another seed | optional |

## PredictionTable (one parquet per fold: `predictions/fNN.parquet`)

Written once by the inference pass (the only heavy step).

| Column | Meaning |
|---|---|
| `date`, `pair` | test-window bar (15m, UTC) |
| `fold_id`, `era` | as declared in the pre-registration: `early`, `late` (judged), `already_read`, `blind`, `excluded` |
| `pred__<head>` | the model's output at the bar (regression value or traded-class probability) |
| `target__<head>` | the model's own label at the bar |
| `fwd_ret` | log(close[t+h] / open[t+1]) — what a trade entered next bar and held h bars earns, gross |
| `in__<col>` | the model's inputs at the bar (for baselines) |
| `state__bbw_hi` | bb_width > its trailing 2,880-bar median (causal) |
| `state__volreg_on` | cross-pair volreg ≥ C1 (causal; NaN = on, as 056q) |
| `candidate` | the strategy's own entry signal at the bar (optional view only, FR-004) |
| `short_warmup` | causal inputs had less history than the normaliser window at this bar (FR-016b) |

Attributes: code commit (recorded only), plan sha, adapter version, per-fold model-key hashes, fitted-artefact provenance per fold (`fit_span`).

## TrainingFrame (per pair, full history; `inputs/<PAIR>.parquet`)

Inputs + own target + `fwd_ret` for every bar, used ONLY to fit baselines on each fold's training span
(`date < test_start − horizon bars`, Constitution XI). Not used for the model under test.

## BaselineFit (per fold, per baseline: `baselines/fNN.json`)

`name` (persistence | linear | tree | null | positive_control), `n_train`, `train_end`, `params`, `seed`,
`status` (`ok` | `unavailable:<reason>`). Predictions are added to the PredictionTable as `base__<name>__<head>`.

## Score (rows of `scores.parquet`)

| Field | Meaning |
|---|---|
| `scorer` | `model` or a baseline name |
| `head`, `outcome` | `own_target` or `fwd_ret` |
| `view` | `all`, `candidate`, `state:<name>=<value>`, `pair:<PAIR>`, `decile:<k>` |
| `fold_id` / `era` | per fold, or pooled per era |
| `metric` | `rank_ic`, `auc`, `bal_acc`, `decile_mean_gross_bp`, `decile_mean_net_bp`, `monotonicity`, `calib_slope`, `pred_sd` |
| `value`, `ci_lo`, `ci_hi`, `n_bars`, `n_days` | CI = 2,000-draw calendar-day block bootstrap, seed 1 |

Paired differences (`model − baseline`) are stored as `scorer = "model-minus-<baseline>"` on the same draws.

## InstrumentCheck (in `report.json` → `instrument`)

`null_at_chance` (per era), `positive_control_above_chance` (per era), `replay_agreement` (per fold: bars
checked, max abs diff, pass), `label_agreement` (share), `void_folds` (scaler span contains test window),
`collapsed_folds`, `artefacts` (per fold: each fitted artefact's `kind` fixed_input_scaler|other, `file`, `hash`,
`fit_span` from its fit-span record, `shared` bool, `max_centre_shift`, `max_scale_ratio`; per-column table in
`scaler_exposure.parquet`), `short_history_folds` (largest centre shift > 0.05), `void_folds` (a shared or test-span
fitted artefact other than a fixed input scaler, XI 1.2.0), `warmup` (per fold share of `short_warmup` bars). Any of
the first four failing → verdict `REFUSED_INSTRUMENT`; void folds are excluded and named.

## Report (`report.json`) and ModelCard (`card.md`)

`spec` (ModelSpec minus callables), `provenance` (commit, plan, adapter, seeds, pass-bar version),
`instrument`, `skill` (per era, per head: model and baselines, primary metric with CI, paired differences),
`economic` (deciles), `states`, `per_pair`, `training_health`, `verdict` (`MODEL_PASS` | `MODEL_FAIL` |
`REFUSED_INSTRUMENT`, per head) and `conditions` (each pass-bar clause, true/false).

## State transitions

`planned → predictions_written → baselines_fitted → scored → judged`. Each step refuses if its inputs are
missing or stale (any fold's model-key hash, the adapter version or the plan sha changed since `predictions_written`;
the repository commit is recorded but does not make tables stale); re-scoring never re-runs inference.
