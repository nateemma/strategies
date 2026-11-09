# Data model — 045

## Trade (results/trades.feather)
| field | type | rule |
|---|---|---|
| tid | int | row id after sorting by (era, open_date, pair) |
| pair, window, era | str | era ∈ {E0, early, late} |
| open_date, t | ts UTC | t = open_date − 15 min |
| net5, net15 | float | profit_abs − stake × 2 × bps/1e4 |
| fwd_ret | float | log close[t+24] − log close[t] (NaN if unmatched) |

## Column (results/columns.json)
| field | rule |
|---|---|
| name | 037 cache column, kind `value`, causality PASS |
| tag | 037 tags.json (indicator / price_level / price_scaled / non_stationary / calendar) |
| eligible | false with reason ∈ {calendar, coverage, degenerate} |
| threshold | pooled median of Δ over matched trades |
| matched_share per era | ≥ 0.90 required |
| minority_share | ≥ 0.20 required |
Controls `ctl:fwd_ret` and `ctl:placebo` are columns with tag `control`.

## Deltas (results/deltas.feather)
Trades × columns matrix of Δ (float32, NaN unmatched); plus `ctl:*`.

## Stage-1 row (results/stage1.json → columns[name])
direction d, gain {early, late, E0}, gain15 {late, E0}, null_p95/p99 {late, E0}, rank {late, E0} (percentile of observed gain in null), pass, spearman_fwd, stratified_gain {late, E0}, n_kept {era}.

## Forecast (results/forecasts.feather)
tid × (column, forecaster ∈ {P, I, N}) → p, bit_hat; stage2.json: BA per era per column per forecaster; skill_I, skill_N = BA − BA_P per era.

## Stage-3 row (results/stage3.json)
column × forecaster → gain {era}, null_p95 {era}, pass; column CANDIDATE iff any forecaster passes.

## Verdict (results/verdict.json)
verdict ∈ {INSTRUMENT_FAILED, NO_CANDIDATE, CANDIDATES}, candidates [names], stopped_at {name: S1|S3|CANDIDATE}, rule_commit.

## State transitions
extract → instrument (a, b) → stage1 (+ c, d) → stage2 → stage3 → verdict → report. Each step refuses if the pre-registration is missing/uncommitted/dirty or its inputs are older than it.
