# Data Model: Post-Model Rules Sandbox

## ScoreTable (parquet, existing or generated)

One (strategy, fold, seed, window). Key: (`pair`, `date`), unique.

| Field | Notes |
|---|---|
| `date`, `pair` | UTC bar; `date` normalised to UTC on load |
| `p_buy`, `buy_argmax`, `enter_long`, `enter_tag` | Existing columns |
| `volume`, `close`, `rvol`, `atr_pct_roll`, `guard_metric`, `close_norm`, `adx`, `bb_width` | Entry-chain columns |
| `p_<head>_<class>` | NNMT heads, such as `p_trading_trade` |

Windows: `test`, `tail` and `startup`. A table source (such as `ARO`, `MT2B`, `SW_ARO_GATEOFF`) identifies the model scored, and several books can share one source.

Validation: rows inside the fold's window only; test rows end at or before the last fold's `test_end` when served to a screen (FR-032).

## ManifestEntry (`manifest.json`)

| Field | Notes |
|---|---|
| `table_id` | Path relative to the strategies repo, or `data:<name>` for the data root |
| `class`, `seed` | Strategy class and seed |
| `model_key` | Hash from `Framework.ModelKey`, or null with `model_key_note` |
| `timeranges` | Test timerange, and tail timerange if present |
| `rows` | Row count |
| `content_hash` | R10 |
| `columns` | `{name: {n, nan, min, max, mean}}` |

Rules: a table on disk with no entry, or whose hash differs, is refused on load, naming the table and what differs. A null `model_key` can't serve a screen.

## BookSnapshot (`books/<book>.json`, committed)

| Field | Notes |
|---|---|
| `book`, `plan`, `params_sha` | Must match the plan; values come from the record and params snapshot, not today's class (research R5) |
| `family`, `exit_params`, `roi` | Inputs to `paths.replay` |
| `entry` | `{"kind": "recorded"}` or `{"kind": "width", "cuts": {...}, "guard": 0.3, "bb_width": 0.035}` |
| `folds` | Per fold: class, threshold, guards, rvol threshold, table source and table id per seed |
| `sizer` | null, or `{rule, thresholds, weights, share}` |
| `held_add` | Resolved `HELD_PAIR_ADD`, or null |
| `entry_score` | The strategy's `ENTRY_SCORE`, or null |
| `max_open`, `stake`, `wallet`, `tradable_ratio`, `min_quote_volume`, `headroom`, `min_stake` | Config values |
| `whitelist` | Ordered pairs (R1) |

## Rule (`rules.py`)

| Field | Notes |
|---|---|
| `name`, `kind` | `gate`, `cap` (any score-based rule, including seed average), `sizer`, `exit`, or `null` for the null rule, which has no class |
| `params` | Declared values, written to the log |
| `needs` | Columns or inputs required; a missing one refuses (FR-015) |
| `apply` | Pure: entry mask and weights, or `paths.Rules` overrides |

Library for v1: `null`, `volreg_gate`, `rate_cap`, `width_sizer`, `seed_average`, `atr_take_profit`, `grace` (FR-025).

## SandboxTrade (in the record's archive)

Freqtrade-shaped fields the evaluators read: `pair`, `open_date`, `close_date`, `profit_abs`, `profit_ratio`, `exit_reason`, `stake_amount`, `enter_tag`, `orders`.

## SandboxRecord (`regime/arms/sbx_<tag>_<fold>_<FOLD>.json` under the sandbox root)

`tag`, `window`, `strategy`, `returncode`, `result_file`, `n_trades`, `trades_hash`, `wallet_profit_pct`, `exit_reason_counts`, `sandbox: true`, `rule`, `seed`, `liveness`.

## ScreeningLogEntry (`screening_log.jsonl`, append-only, committed)

`date`, `rule`, `params`, `book`, `seeds`, `class_rating`, `gain_error`, `verdict_per_seed`, `early_gain_pp`, `late_gain_pp`, `liveness`, `outcome`, and `near_miss_sent` (false until the user sends it, recorded as a new line).

`outcome`: `PASS`, `FAIL`, `INCONCLUSIVE`, `MISSING`, `INERT`, `CANNOT_PASS_SEEDS` (fewer than 2 seeds). Only `PASS` counts as passing; `INCONCLUSIVE` and `MISSING` take their name from `judge_one`.

## VerificationPreregistration (`verification_preregistration.json`, committed before comparing)

`rows` (R8, each with class, arm tag, control tag, seed and fold ids), `tolerances` (`trade_match_min` 0.98, `wallet_pp_max` 0.5, `gain_abs_pp` 1.0, `gain_rel` 0.25, `sign_above_pp` 1.0), `early`, `late`, `date`.

## VerificationReport (`verification.json`, `verification.md`)

Per arm: match share on (pair, entry bar, exit bar), per-fold wallet differences, per-fold and per-half gains, divergences with `cause` and `size_pp`.
Per class: `VERIFIED` or `UNVERIFIED`, and `gain_error_pp` (largest half-gain error across the class's rows).

### Class rating transitions

```text
(unrated) -> VERIFIED     every row in the class is within tolerance
(unrated) -> UNVERIFIED   any row is outside tolerance
UNVERIFIED -> VERIFIED    a replay fix with a named cause, then all rows within the unchanged tolerances
```

The tolerance file is never edited after the freeze; `verify.py` refuses if it has changed since its commit or is uncommitted.
