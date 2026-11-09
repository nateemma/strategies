# Data Model: Degraded-Oracle Sweep (043)

## LeakedSignal (registry entry, `utils/LeakOracle.py`)

| Field | Type | Rule |
|---|---|---|
| name | str | unique in the registry; re-registering the same name with a different function raises |
| value_fn | callable(strategy, df) -> pd.Series | continuous future value; the bit is `value > 0`; NaN where the future is unknown |
| horizon | int or str | int ≥ 1, or the name of a strategy parameter whose `.value` is an int ≥ 1 |

## OracleConfig (class attribute `LEAK_ORACLE`)

| mode | fields | validation |
|---|---|---|
| off | — | default; no work, no sink, never raises |
| perfect | — | bit' = bit |
| flip | p ∈ [0, 0.5], seed ≥ 0 | bit' = bit XOR (u < p) |
| magnitude | k ≥ 0, seed ≥ 0 | bit' = (r + k·σ·z) > 0 |
| replay | file (feather: pair, date, bit) | bit' = file bit; a candidate missing from the file → 0, counted |

Any mode other than off: run mode ∈ {backtest, hyperopt}, or `LeakOracleRefused` is raised.

## Sink row (feather, one file per class × pair × run)

Path: `user_data/data/leak_oracle/<Class>/<pair>__<first-date>__<last-date>.feather`.
Columns: `date` (UTC), `r` (float), `bit` (int8), `sigma` (float), `u` (float), `z` (float),
`oracle_bit` (int8), `entered` (int8, `enter_long` after the oracle). Rows: candidates only. File
metadata (a JSON sidecar of the same stem): class, mode, level, seed, horizon, `n_nan_horizon`,
`n_candidates`.

## Arm (generated class + plan)

`Ichimoku_LO_<tag>`, where tag ∈ `off`, `perfect`, `flip_p{p×100:02d}_s{seed}`,
`mag_b{BA×100:02d}_s{seed}`, `replay_logistic`. The magnitude tag carries the nominal BA, and k comes from
`calibration.json`. Each arm has two plans: `plan_lo_<tag>.json` (15 folds, windows copied from
`plan_st_g24_rev_pw.json`) and `plan_lo_<tag>_e0.json` (window e0 = 20220101-20230101).

## Calibration (`research/leak_oracle/calibration.json`)

`{nominal_BA: k}` for magnitude, plus the census sha and the achieved BA per entry. It is written once,
before the sweep, and the sweep refuses to run if it is missing.

## Sweep cell (`research/leak_oracle/results/cells.json`)

Per arm × era: `n_trades`, `gross_profit_abs`, `net_profit_abs` at s = 5 and 15 bp, `profit_pct`,
`max_dd`, realised BA / accuracy / precision on that era's candidates, and `n_candidates`.

## Achievable-skill result (`research/leak_oracle/results/achievable.json`)

Per predictor × era: BA, accuracy, precision, CI95 of BA, `n_candidates`, `small_move_error_share`.
Out-of-sample logistic bits are also written to `user_data/data/leak_oracle/replay_logistic.feather`
(pair, date, bit) for the replay arm.
Null control rows are included. A failed null blocks the whole file (the verdict refuses to run).

## Verdict (`research/leak_oracle/results/verdict.json`)

`{"verdict": "BUILD"|"DONT_BUILD"|"INCONCLUSIVE", "per_era": {e: {"B_magnitude", "B_flip",
"A_best", "best_predictor", "gap", "replay": {"net", "curve_net_at_BA", "flag"}}}, "rule_commit": sha,
"instrument_checks": {...}}`. A zero-trade cell makes its era INCONCLUSIVE (FR-012).

## State transitions

Arm: `generated → planned → evaluated (per window) → pooled → scored`. run_folds skips windows that
already have a record. A re-run of a level needs its records moved aside (pitfall from memory
`reference_fold_scoring_pitfalls`).
