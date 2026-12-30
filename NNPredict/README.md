# NNPredict — Neural Network Regression Strategies

The regression counterpart of `NNNC`: the model predicts a **continuous** future-gain value rather
than a class, and a per-pair gate turns unusually strong predictions into entries. For setup, data,
backtesting and the shared framework, see the [main README](../README.md).

> **Status (2026-11-17, features 055–057).** The working model is `NNP_TGT_RAW16` (`NNPredict_LSTM_RawInd` trained on
> the 16-bar raw-return target, `_zlema_target.py`), studied on a stake-150 book (`config_wf_b150w.json`, 10 slots).
>
> - **055/056 (ZLEMA targets, `research/zlema_target/`, `research/atr_sizer/`, `research/book_gates/`):** smoothed
>   ZLEMA targets lose to the raw-16 control. On raw-16, a per-fold `bb_width` filter (`_atr_sizer.py`) PASSes both
>   eras (late +90, the first positive late book); a cross-pair volatility gate and a post-loss ×1.5 up-size are
>   rank 1 against placebos in both eras but significant early only; the blind fold f15 lost money (filter −48 vs
>   control −159).
> - **057 model check (`docs/MODEL_CHECK.md`, card `research/model_check/runs/nnpredict__NNP_TGT_RAW16__tgt_raw16/`):**
>   framework-free, the model has real out-of-sample skill in both eras (rank IC vs the realised 16-bar return 0.059
>   early, 0.071 late; the top prediction decile clears 10 bp in both) but a linear model and a small tree on the same
>   inputs match or beat it, so `MODEL_FAIL` by the pre-registered bar: the LSTM adds nothing beyond its inputs. Its
>   skill is positive in low band width too, so the book's low-width losses come from the entry, not the model.
> - **057 entry diagnosis (`research/model_check/diag_entries.py`):** within the model's top-decile gbb bars, the
>   rolling-z buy rule (below) keeps the half that earns ~30 bp less (both eras), and the strategy's exits give back
>   ~18 bp/trade versus simply holding 16 bars. Arms testing a fixed previous-fold-q90 entry (`_q90_entry.py`) and a
>   16-bar exit are running (`research/entry_q90/preregistration.json`).
> - **Shared scaler / warm-up:** the global `main_scaler` (6 of 24 inputs) and the 64-bar inference warm-up were both
>   measured IMMATERIAL (057 M2/M3); Constitution XI 1.2.0 permits the shared fixed input scaler.
>
> **Status (2026-10-20, feature 039 DONE, `research/nnpredict/report.md`):** on the 15-fold harness every
> NNPredict model loses money standalone (best: Ridge on the excursion target at H = 32, −11.0 pp).
> `NNPredictStrategy` carries the NNNC entry framework.
>
> **Defaults since 2026-10-20 (039 adopted):** entry = the model AND the gbb trigger
> (`ENTRY_MODE = "trigger_and_model"`, `TRIGGER_NAME = "gbb"`), guards open, percentile magnitude
> floor. On `NNPredict_LSTM_RawInd` that is −12.7 → +29.7 pp (IMPROVED, both halves), and the plain
> class reproduces the 039 gate arm's trades on 15/15 folds. On `st_g24_rev`'s exits the gbb trigger
> alone still beats it, so the gain is the trigger's.
>
> **Where NNPredict earns its keep is as a width-book sizer.** The excursion-H32 Ridge's predicted move
> sizes `w_aro`'s book to 57.0 vs 51.4 pp (IMPROVED), still below `cs_aro` 59.9.
>
> Combined with ARO's p_buy (`cs_aro_nnp`, the cs_mix design) it ties `cs_aro` (59.6 vs 59.9, FAIL),
> so `cs_aro` stays the NNNC reference. The wavelet `Coeff` family is the one line not yet run on the
> 15 folds.
>
> **Weights:** `NNPredict_*` base classes pin no training window, so they are *mainline* models
> (`saved_data/mainline/`, found under any pairlist). `NNPredict_LSTM_RawInd`'s 11-pair weights are
> adopted there (2026-10-20).
>
> The 039 record classes pin what they ran: `_OP` arms are model-only (`_operating_point.py`), and the
> as-shipped models stage runs `<Class>_Pre039` (`_pre039.py`).

## Target (`target_mode`)

All targets are in ATR units, clipped to ±8 and scaled to [−1, +1]. H = `HORIZON` (4 by default).

| Mode | Label at candle i |
|---|---|
| `"point"` (default) | close-to-close return from i to i+H |
| `"excursion"` | the dominant signed move within the next H candles (the larger of the rise and the fall), i.e. what a trade could capture |
| `"stop_aware"` | the point return, unless the exit stack's ATR stop (with grace) would have been hit first, in which case the realised stop |

`add_additional_indicators` also adds two pre-normalised inputs: `current_gain` (the backward H-candle
return) and `recent_gain` (the backward excursion).

## Signal gate (`get_predictions`)

Over the last `rolling_window` (200) predictions of each pair:

| Condition | Action |
|---|---|
| z-score of the prediction ≥ `entry_z` (1.0) **and** prediction > magnitude floor | BUY |
| z-score ≤ −`entry_z` **and** prediction < −floor | SELL |
| otherwise | HOLD |

The floor is a rolling `magnitude_pctile` (0.60) percentile of |prediction| (`magnitude_floor_mode =
"percentile"`, the default since 039), or `max(min_magnitude, mag_std_mult × rolling std)` (`"absolute"`,
`min_magnitude` 0.10, `mag_std_mult` 0; the default before 039). A BUY becomes an entry only on a bar
where the gbb trigger also fires (the 039 default gate) and the entry guards pass (open by default).

This replaced the original rolling-quantile gate (q90/q10), which fired constantly when predictions
were smooth (see memory: label smoothing backfires). The 057e arms test a different q90: a FIXED per-fold cut (the
previous fold's out-of-sample 90th percentile, pooled across pairs) on top of the gbb trigger, not a rolling one; the
057 diagnosis found the rolling z-score rule selects the weaker half of the model's top-decile bars. The gate settings act after the model, so they
do not change the model key, and changing them reuses the trained weights (039 fix).

## Backends

| Class | Model |
|---|---|
| `NNPredict_Ridge` | sklearn Ridge on the flattened feature window (saves `.joblib`). The cheap floor every model must beat |
| `NNPredict_LSTM_Raw*` | 039 plain-LSTM regressors (MLX `LSTM_RAW`) on raw8 + gains, + indicators (`RawInd`), or + lagged returns (`RawRet`); `_OP` twins run at the NNNC operating point |
| `NNPredict_LSTM` | Keras LSTM regressor |
| `NNPredict_MLX_LSTM` | MLX hybrid LSTM (parallel resize and conv branches into an LSTM) |
| `NNPredict_MLX_MultiHorizon_LSTM` | Joint multi-horizon heads. Failed: the shared backbone fits the easiest horizon (memory) |
| `NNPredict_Coeff*` | Ridge on wavelet-coefficient features (`utils/Wavelets.py`). The `_Exc` config was the best pre-harness result (8/8 windows on its own 8-window walk-forward); excluded from 039 while `Wavelets.py` has uncommitted edits |

## What earlier work established (memory)

- **Fit metrics are decoupled from P&L.** Regularisation, PCA, horizon sweeps and feature smoothing
  moved ρ or R² but not walk-forward P&L. Only cutting turnover (`min_magnitude`, a cliff between 0.10
  and 0.20) and the excursion target helped.
- **Prediction spread is not a quality measure.** An adaptive floor based on it removed winning pairs.
- **Joint multi-horizon training fails,** and label smoothing backfires with z-score or quantile gates.

## NNPredict_Width: the filter book, ready to train and run

`NNPredict_Width` is the band-width filter book (`NNP_TGT_RAW16_BWF_B150`: the model's entries, only where the bands are wide) with its cut learned in training,
so it can be trained on any dates. Backtests on a 2,500 wallet with 150 a trade, one training seed:

| | June 2023 to 2024, a year | 2025 to September 2026, a year | 7 September to 6 December 2026, total |
|---|---|---|---|
| Learned | +17.2 % | +6.8 % | −0.6 % |
| Hand-set | +17.4 % | +7.4 % | −0.7 % |
| Cash (3-month US T-bills) | 5.0 % | 3.9 % | |

- With learned numbers it just misses our floor of cash + 3 points a year in the recent half (2.9 points).
- **Binance.US raises its fees on 15 January 2027.** These figures use 0.10 % a side. This book makes about 800 small trades a year, so
  the new fees (0.50 / 0.90 % maker / taker for most altcoins at small volumes) would hit it hard; not worked out.
- 2022 was not tested. Provisional.

Run everything from the freqtrade folder, with this repository in `user_data/strategies`. The model needs an Apple Silicon Mac (MLX). `no_api.json` turns
off freqtrade's web interface, whose login is empty in the settings file; leave it out once you have set your own.

```
export PYTHONPATH=user_data/strategies

# 1. candles
freqtrade download-data -c user_data/strategies/config/config_wf_b150w.json -c user_data/strategies/config/no_api.json --timeframes 15m --timerange 20210101-

# 2. scalers, once; keep an existing saved_data/main_scaler.pkl, as replacing it invalidates every model trained with it
freqtrade backtesting -c user_data/strategies/config/config_wf_b150w.json -c user_data/strategies/config/no_api.json --strategy-path user_data/strategies/Framework --strategy CreateScalers --timerange 20210101-20260101

# 3. train: the first backtest trains the model and saves calibration.json beside it. Its printed profit means nothing
freqtrade backtesting -c user_data/strategies/config/config_wf_b150w.json -c user_data/strategies/config/no_api.json --strategy-path user_data/strategies/NNPredict --strategy NNPredict_Width --timerange 20210101-20260101

# 4. test on later candles
freqtrade backtesting -c user_data/strategies/config/config_wf_b150w.json -c user_data/strategies/config/no_api.json --strategy-path user_data/strategies/NNPredict --strategy NNPredict_Width --timerange 20260101-

# 5. dry run (never trains)
freqtrade trade --dry-run -c user_data/strategies/config/config_wf_b150w.json -c user_data/strategies/config/no_api.json --strategy-path user_data/strategies/NNPredict --strategy NNPredict_Width --db-url sqlite:///tradesv3.nnpredict_width.sqlite
```

We ran all steps but the download in a clean copy (trained on 2023 to 2025), and the dry run for a few minutes only.

Study 125 (`specs/125-learned-width-numbers/`, `research/width_learned/`). The volatility sizer (`_atr_sizer.py`) now
also logs a warning when it has no cut for its training dates; before, it silently used plain stakes.

## Adding a variant

1. Create `NNPredict_<Name>.py`, inheriting `NNPredictStrategy` (or a concrete class).
2. Choose the backend via `get_classifier_type()`, or `classifier_type` for MLX.
3. Merge any parameter dict from the parent (`{**Parent.buy_params, ...}`).
4. Check the model itself first: `python -m research.model_check all --adapter nnpredict --plan <plan>` (the
   `nnpredict` adapter covers any NNPredict regressor; declare its eras in `research/model_check/preregistration.json`).
   It must beat persistence and a linear model on its own inputs before its arms are worth backtesting.
5. Evaluate it on the 15-fold harness (`evaluation/run_folds.py`). See 039's and 056's plans.

Post-model mixins (they never change the model key): `_atr_sizer.py` (056 per-fold filters / stake tilts / volatility
gate / post-loss up-size), `_q90_entry.py` (057e fixed-cut entry and N-bar hold exit), `_operating_point.py`,
`_pre039.py`.
