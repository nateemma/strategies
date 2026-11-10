# Data model: 047

## Trade (input, 045 `results/trades.feather`, read-only)

| field | type | note |
|---|---|---|
| tid | int | row id (stable) |
| pair, window, era | str | era ∈ {E0, early, late} |
| open_date, t | timestamp | t = signal bar = open − 15 min |
| net5, net15 | float | USDT, profit − 5 or 15 bp/side × stake |
| fwd_ret | float | 045's 24-bar return (not used; 047 computes fwd_ret(h)) |

**Validation**: the row count must be 1583, and the SHA-1 of (pair, open_date, profit_abs) must equal the pre-registered value (check e).

## Series (grammar entry, `grammar.py`)

| field | type | note |
|---|---|---|
| id | str | e.g. `guard_p09` |
| family | a / b / c / d / ctl | ctl = positive control |
| a | str | cache column, `close`, or `zlema:<n>` |
| b | str or float | cache column, `zlema:<n>` or constant |
| extras | list[str] | which mechanical extras apply (R9) |
| aliases | list[str] | filled by events.py (R5) |

## Event row (`events.json` + `events.feather`)

The key is (series id, dir ∈ {up, down}, h ∈ {4, 16, 48, 96}).

| field | type | note |
|---|---|---|
| bit per trade | int8 | 1 / 0, −1 when undefined |
| fwd_ret_h per trade | float | log(close[t+h] / close[t]), NaN when undefined (one column per h) |
| matched share per era | float | |
| base_rate | float | on matched trades |
| eligible, reason | bool, str | coverage / degenerate (R6) |

## Stage-1 row (`stage1.json`)

The key is the event row key.

| field | note |
|---|---|
| kept_side | 1 = fires, 0 = does not fire (chosen on early) |
| gain[early, late, E0] | raw, USDT per trade, net5 |
| sgain[late, E0] | return-stratified |
| p99_raw[late, E0], p99_strat[late, E0] | null 99th percentiles |
| rank_raw, rank_strat | null percentile ranks of the observed values |
| stat | min of the four confirm ranks; ties broken by the mean raw gain |
| pass | all four above p99 |
| net15 gains | descriptive |

## Forecast (`mech_forecasts.feather`, `stage2_forecasts.feather`)

The key is (tid, event row key, forecaster ∈ {mech, I, N}).

| field | note |
|---|---|
| p, base_rate, bit_hat | as 045 (bit_hat = p > base_rate; −1 when undefined) |
| window | test window id |

## Stage-0 row (`stage0.json`)

For each event row key: the balanced accuracy per era on trades, the balanced accuracy per era on candidate bars, the base rate, n.

## Stage-2 row (`stage2.json`)

For each survivor:
- per forecaster: the gain per era, the p95 per era, the balanced accuracy per era, and pass;
- the label (MECHANICAL / FORECAST / none);
- the break-even curve (q, BA, median late gain, median E0 gain) and the break-even BA.

## Verdict (`verdict.json`)

- verdict: INSTRUMENT_FAILED, NO_CANDIDATE or CANDIDATES;
- candidates: a list of {event, label};
- stopped_at: for each of the top 20 events by stage-1 statistic, one of excluded / stage1 / stage2 / candidate;
- instrument_ok;
- rule_commit.
