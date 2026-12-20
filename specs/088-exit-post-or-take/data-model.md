# Data Model: Kraken exit post-or-take model

## Decision (`out/decisions.csv`)

| Field | Meaning |
|---|---|
| `id` | `<period>_<seed>_<pair>_<decision time ISO>` (unique) |
| `period` | `wf` / `y22` / `f15`; `era` = early / late (wf), 2022, f15 |
| `seed`, `fold_id`, `pair`, `open_date` | the MX trade |
| `time` | decision minute (post's 1-minute candle open, UTC) |
| `reason` | exit reason |
| `close`, `post`, `tick` | decision close, post price, tick |
| `outcome` | `maker` / `fallback` / `same_price_taker` |
| `fill_price`, `fill_at` | executed exit |
| `amount` | stake / open rate |
| `f_maker`, `f_taker` | the trade's Kraken fees (tiered) |
| `post_net_bp`, `take_net_bp`, `saving_bp` | net exit vs close for post and take; take − post |
| `saving_usd` | saving_bp × amount × close / 1e4 |

Validation: one row per custom exit with a real order; excluded rows (replaced by stop/ROI) counted in the manifest;
`saving_bp` ≈ −(f_t + s − f_m) − post distance for maker fills (negative), positive for most fallbacks.

## Trade window (`pot_windows/<SYM>USD/<id>.parquet`, not committed)

| Field | Meaning |
|---|---|
| `ts` | trade time, float seconds UTC |
| `price`, `volume` | |
| `side` | `b` / `s` (taker side) |
| `otype` | `m` / `l` |
| `trade_id` | Kraken id |

Window = [time − 30 min, time + 16 min). Complete when the last page's cursor passed the end. Manifest entry: id,
rows, first/last ts, sha256, fetched_at.

## Feature row (`out/features.csv`)

`id`, `bal_1`, `bal_5`, `bal_15`, `lcount_5`, `vol_15`, `ret_1`, `dist_bp`, `is_tp`, `is_time`; candle-only:
`c_ret_1`, `c_range_1`, `c_ret_5`; `n_trades_15`, `empty_1` (no trades in the decision minute).
Validation: built only from trades with `ts < time + 60`; the truncation test rebuilds identical rows.

## Screen result (`out/screen.json`)

Per model (`logit`, `tree3`, `candle`, `random_k`) × fit (`fit_a` 2022→2023–24, `fit_b` 2022–24→2025–26, `fit_c` →f15) × test period: n, take share,
dollars saved, bp saved per custom exit, points/yr, bound share, accuracy (reported). Then `pass` booleans per
condition and the verdict `PASS` / `STOP`.

## Instrument (`out/instrument.json`)

Windows present share per period (≥ 98 %), verify agreement (≥ 99 % of minutes), truncation test (0 changes), label
reconciliation vs 829ceb69 (fallback rows, within 1 % per period), decision counts vs `mx._mech` custom exits, `pass`.

## State

decisions → fetched → verified → featured → instrument PASS → pre-registered → screened (PASS / STOP). A failed
instrument blocks `screen` (it refuses), and is fixed by an amendment before any saving is read.
