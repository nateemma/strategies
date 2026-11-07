# Research: Post-Model Rules Sandbox

## R1. Entry walk order

**Decision**: Walk bars in time order. Within a bar, pairs holding an open trade come first, then the rest in the config's whitelist order. For each pair: entry first, then that pair's exit. So exits of already-open trades free their slots and stakes before any new entry on that bar, whatever the whitelist order; a trade opened and closed on the same bar frees them only for later pairs.

**Rationale**: `freqtrade/optimize/backtesting.py::backtest_loop` does entries (step 2) before exits (steps 4 and 5) per pair, and `_time_pair_generator_det` lists pairs with open trades first ("Pairs that have open trades should be processed first"). `entries.py` documents same-bar order as not modelled, and this is the "pair re-sequencing" source named in the spec.

**Corrected during verification**: the first version of this decision used whitelist order alone, missing `_time_pair_generator_det`. Verification found it on May 2022's wallet-bound bars (`research/rules_sandbox/replay_fixes.json`).

**Alternatives**: Sort by entry bar only (`entries.py`): rejected because it cannot reproduce contention.

## R2. Wallet

**Decision**: Model available stake as `min((10000 + closed profit) * 0.99 - open stakes, 10000 + closed profit - open stakes)` at the point in the walk, and cap stake by it; refuse below the 10 minimum stake. Stake = `min(900 * weight, previous bar's quote volume / 10, available)`, refused if quote volume is below 1,000.

**Rationale**: cs_aro sizes up to 1.333x, so ten slots can exceed the 9,900 tradable balance and the wallet binds. `entries.py` lists wallet shrinkage as not modelled. Amount precision rounding (899.x of 900) is left out; its effect is under 0.2% of a stake (`evaluation/books.py::FULL_FILL_TOL`).

**Alternatives**: Ignore the wallet: rejected for sizer arms. Model precision per pair: rejected as too small to matter, and it can be added if verification names it.

## R3. Running the evaluators on sandbox records

**Decision**: Write a tree under `user_data/data/rules_sandbox/<run>/` shaped like the real one (`evaluation/folds/plan_<tag>.json`, `regime/arms/<tag>_<fold>_<FOLD>.json`, `backtest_results/<zip>`). A context manager sets `judge.STRAT`, `pool.ARMS` and `bootstrap.BT_RESULTS` to that root and restores them on exit. Evaluator source is not edited.

**Rationale**: These are the only path bindings (`judge._plan`, `judge._rec_path`, `pool.arm_record`, `bootstrap._trades`). `pool.py` already pins `bootstrap.BT_RESULTS` this way, so the pattern exists. None of them imports freqtrade at module level: `judge` imports it lazily inside `refusals`, which the sandbox does not call. The test suite confirms this.

**Alternatives**: Add a path argument to the evaluators: rejected by FR-011. Write into `regime/arms`: rejected by FR-012.

## R4. Marking sandbox output

**Decision**: Tags are prefixed `sbx_`; each record has `"sandbox": true`; `records.py` refuses any root inside the strategies repo; every result is labelled SCREEN. A test scans `regime/arms` for the prefix.

## R5. Freqtrade-free book settings

**Decision**: A build step (`snapshot.py`, with freqtrade) writes each book's exit params, ROI, width cuts, fold thresholds, guard values, rvol threshold and rates to committed JSON. Replay reads only that JSON.

**Rationale**: `feasibility.exit_setup` loads strategy classes, which imports freqtrade. A committed snapshot also makes a screen's settings reviewable and lets the snapshot's params SHA be compared with the plan's `params_sha` (a mismatch refuses).

**Source of settings**: The arm's own record and plan, not the class as it stands today. Fold classes get reused: `NNNC_ARO_f00.json` now has 24 h grace, while `wf_aro_a029` ran at 6.5 h. So exit values come from the plan's `params_snapshot` where it has one, and attributes (startup, ROI, position adjustment, `HELD_PAIR_ADD_RESOLVED`) from the record's `framework_resolved`. The class only fills what neither holds. `exit_config_hash` in the record is compared with a hash of the snapshot's values where they can be reproduced.

## R6. Bars

**Decision**: `cache.py` builds per-pair `.npz` bar snapshots (dates, OHLCV, atr, rvol, guard metric) once using `feasibility.bars_for`, which needs `research.clfstudy.data.populate` and so may import freqtrade; replay only reads them. They go under the data root, and their build inputs are recorded.

**Note**: `atr_pct_roll` and `guard_metric` from `populate` differ from the strategy's on about 5% and 1% of rows through warm-up, so replay overlays each fold's table values on them. The price tick is not inferred from a window's prices: bars store `Backtesting.price_pair_prec` (`get_tick_size_over_time`), fixed on a trade at its open.

## R7. Held-pair add

**Decision**: Replay the trade to find its plain exit. For each bar `a` in the hold whose previous bar signals, in order: require age at least `min_age_hours`, net profit above 0 at `open[a]` when `in_profit_only`, and no custom exit or un-suppressed ROI firing at `open[a]` (`exit_due`), quote volume at least 1,000, and stake at least 10. Then average the open rate, restart the clock and stop at `a` (as `TRADE_CLOCK_FROM_LAST_FILL` and `after_fill` do), and replay from `a`. Stop after `max_adds`.

**Rationale**: This follows `EntryFramework.adjust_trade_position`'s check order. Re-anchoring is an approximation of `recalc_trade_from_orders`; `cs_aro_hp` tests it, and it has its own rating row, so a miss here does not affect the rule classes.

**Alternatives**: Leave adds out: rejected, since the spec requires them and 031 is the NNNC default.

## R8. Which arms verify which class

**Decision** (frozen in `verification_preregistration.json`):

| Class | Arm tag | Control tag | Seed |
|---|---|---|---|
| sizer | cs_aro | w_aro | 1 |
| sizer | cs_aro (`_fNN_s2`) | w_aro_s2c | 2 |
| gate | sw_aro_gate | sw_aro_gateoff | 1 |
| exit | sw_aro_c2 | wf_aro_a029 | 1 |
| exit | wf_aro_g24 | wf_aro_a029 | 1 |
| cap | mt2brc | mt2b | 1 |
| cap | mt2brc (`_fNN_s2`) | mt2b (`_fNN_s2`) | 2 |
| cap | mt2brc_e12 | mt2b_e12 | ensemble |
| cap | mt2b_e12 | mt2b | seed average |
| cap | y22brc | y22b | 1, 2022 quarters |
| add | cs_aro_hp | cs_aro | 1 |

Trade and wallet tests apply to both sides of every row, which also covers the books with no rule of their own. The 2022 row has no early and late split, so its gain test applies to the summed quarters; it counts toward the cap rating (FR-018, FR-030). Its models trained on later data, so a miss there is about the replay, not the rule.

`sw_aro_gate` is compared with `sw_aro_gateoff`, not `wf_aro_a029`: the gate needs a 4096-bar startup and indicators' warm-up shifts model scores, so a comparison with the 64-bar control would mix the gate with the startup effect. `research/nnnc_switches/judge.py` reports that same effect separately. It needs a score table at startup 4096, which doesn't exist yet.

Each row's exact tags and record paths are confirmed when the file is frozen. A row missing a record is removed with a stated reason before any comparison.

## R9. Feasibility spike

**Decision**: Before building the rest, replay f00 of w_aro and mt2b with a minimal walk and read the trade match. This takes an afternoon or less and localizes any missing mechanic (Principle VII).

## R10. Manifest hash

**Decision**: `content_hash` = SHA-256 over the table sorted by (pair, date), hashing column names and each column's bytes. Numeric columns are compared by value with file encoding removed, so a rewritten parquet of identical values matches. Per-column summaries hold count, NaN count, min, max and mean.

**Rationale**: A file hash changes with the parquet writer version. Hash checks happen once per table per process, on first load.

## R11. Provenance for tables

**Decision**: `signals/` tables map through `signals.py`'s plan maps and `meta.json`; `bear2022/tables` map by name (`wf_sN`, `wf_e12`, `2022*`) to classes. The model key hash comes from `Framework.ModelKey.locate_for` at build time. A table whose class can no longer be resolved gets `model_key: null` with a reason, can't serve a screen, and is listed in the build report.

**Note**: `meta.json` has the user's uncommitted edits, and the manifest build only reads it.

## R12. Validation tails

**Decision**: Generate on demand with `head_sizer.signals.two_pass` and `pick_mt2t.tail_rows`, one fold per process (`rates_e12 --one` exists because an all-in-one run was killed for memory on f14). Verification doesn't need tails: rates come from `research/bear2022/fix_rates.json`. Fill ARO seeds 1 and 2 as the first use needs them; a test checks one fold.

## R15. Startup rows

**Decision**: `cache score --startup` runs the same pass as the test table without trimming the startup bars, and stores those rows as a separate `startup` window. Its test rows must also match the existing table within 1e-6, which adds a reproduction check. Rate cap reads startup rows then test rows.

**Rationale**: `RateCapMixin` computes its rolling quantile over the backtest dataframe, which holds 64 startup bars before the test window. Existing tables drop them, so a recomputation differs until the window is full: `research/bear2022/fixes.py` only compares after `RC_WINDOW + 64` bars for this reason. That is about 2,944 of about 8,640 bars per fold, too many to leave as a known error.

**Alternatives**: Accept the error and let verification show it: rejected, since it is a known cause and the fix is inference only.

## R16. Lookahead check

**Decision**: For every rule, `rules.check_lookahead` computes the effect on the full table and on tables cut at several bars, and requires equality over the overlap. `screen.py` runs it before any replay and refuses a failing rule. Rules with history, such as rate cap, are fed the same startup rows on both sides.

**Rationale**: Principle V requires end-to-end measurement, and rules are the one new place future data could enter: the tables themselves come from existing causal pipelines. Replay exits are already causal in `paths.py`, and `first_touch` is only read through closed candles.

## R13. Entry-score declaration

**Decision**: `ENTRY_SCORE: str | None = None` on `EntryFrameworkMixin`, naming a score-table column, plus entry in `MODEL_KEY_IGNORED`. NNNC declares `"p_buy"` and NNMT2 `"p_trading_trade"`. The attribute changes no runtime path, and the rule layer reads it from the book snapshot.

**Regression**: Re-run `cs_aro` and `mt2b` for 15 folds with `evaluation/run_folds.py` under `sc042_bytecheck_*` tags, and compare `trades_hash` with the records, as 029's 15/15 and `regime/arms/sc003_035_bytecheck_*` did. The model key must also be unchanged, which a test checks.

**Order**: The declaration lands before snapshots are built and before verification, so cap rules never change after they are verified.

## R14. Selection-bias guard

**Decision**: `cache.py` clips every table served to a screen at the last fold's `test_end` and raises if a request goes past it. Confirmation adds the forward window only in `PROMOTION.md`.
