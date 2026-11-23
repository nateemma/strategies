# 070 stage 2: pair selection by trailing sandbox net5

Rules: `preregistration.json` (stage2_edge, rule) and `preregistration_amendment1.json` (the 20 eligible per fold, from
`stage1.json`). Nothing here changes a rule; this file records how each one is carried out.

## Run

From `user_data/strategies`, prefix each command with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m`.

```bash
research.pair_universe.stage2 book          # snapshot -> book_w_free_b150w.json (done)
research.pair_universe.stage2 reproduce     # instrument gate -> stage2_reproduction.json (done: PASS)
# after the GPU job: MLX inference, one fold per process, refuses while `pgrep -f research.flh` finds anything
while true; do PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.pair_universe.stage2 tables --run pu1 --next; [ $? -eq 3 ] || break; done
research.pair_universe.stage2 select  --run pu1   # -> stage2_selection.json
research.pair_universe.stage2 compare --run pu1   # -> stage2_compare.json
research.pair_universe.stage2 verdict             # -> stage2_verdict.json
```

Exit codes: 0 done, 2 refused, 3 (`tables --next`) more folds remain. `select`, `compare` and `verdict` refuse unless
`stage2_reproduction.json` says PASS and every table and bars file they need exists. Tests:
`PYTHONPATH=.:evaluation ../../.venv/bin/python -m pytest research/pair_universe/tests -q` (synthetic, no tables).

## Files

| File | What it is |
|---|---|
| `stage2.py` | all subcommands |
| `book_w_free_b150w.json` | sandbox book snapshot, made by `research/rules_sandbox/snapshot.build` from the arm records (spec: ARO tables, seed 1, width entry, base `NNNC_W_FREE`) |
| `stage2_reproduction.json` | sandbox vs the recorded freqtrade w_free_b150w arms, current 10, existing ARO tables |
| `stage2_tables.json` | manifest of the new tables (run, fold, window, class, model key, pairs, content hash) |
| `user_data/data/rules_sandbox/pair_universe/<run>/` | `fNN_trail.parquet`, `fNN_test.parquet`, `bars/*.npz` (not committed; never overwritten: a rebuild takes a new run id) |
| `stage2_selection.json`, `stage2_compare.json`, `stage2_verdict.json` | per-fold scores and SELECTED; the three universes' test replays; the both-halves rule |

## How each rule is carried out (assumptions)

- **Book.** The w_free_b150w fold records carry NNNC_ARO_fNN's model keys, so the snapshot uses the ARO source like
  `w_aro`. Stake 150, wallet 2500, max_open 10, no held-pair add, no sizer, no gate (from the records).
- **Instrument gate.** `verify.compare_book` and `verify.level` on the snapshot, with the frozen tolerances (`frozen_check`
  first). verify's gain test compares an arm with its control. With one book, each half's summed fold wallet % (replay vs
  freqtrade) counts as the gain and the control is 0. Each fold's ARO table must also carry the arm's model key.
- **Replay.** Each replay runs through `books.replay_fold` itself. The cache readers (`load_table`, `load_bars`,
  `load_ticks`) are pointed at the run's table and bars, the book's whitelist is replaced by the universe, and the fold
  dates are replaced by the window. Checked on the current 10 with the existing tables: the result is identical to the
  reproduction on all 15 folds (wallet diff 0).
- **Isolated** means a whitelist of that one pair, with the same wallet, stake, max_open, fees, liquidity cap, entries and
  exits.
- **Trailing window** is [test start - 365 days, test start). Bars go from the first bar at or after the start to the
  last bar before the test start. A trade still open at the window end closes there, as at a fold end. The fold's own
  WIDTH_CUT and the fold's weights are used. The model is in-sample over this window, but no model output enters the width
  book: entries read guard_metric, bb_width, volume, rvol and the guards, and exits read the bars plus the table's atr and
  guard metric (`enable_exit_signal` is false).
- **net5** is the sum over trades of `profit_abs - stake x 2 x 5 bp`, in USDT. `profit_abs` already pays the replay's
  0.1% per side. This follows the research/entry_q90 convention.
- **Selection.** Pairs with fewer than 15 trailing trades are not ranked. The remaining pairs are sorted by net5
  descending, ties broken by pair name, and the top 10 are taken. If fewer than 10 are rankable, all of them are
  selected and the fold is flagged `short` (the pre-registration does not cover this case).
- **Random universes.** For each fold, `numpy.random.default_rng(seed).choice(sorted(eligible 20), 10, replace=False)`,
  seeds 701..710, with the same seeds in every fold. The "random-universe mean" of a half is the mean over seeds of that
  seed's net5 summed over the half's folds.
- **Universe order.** CURRENT runs in config order, SELECTED in rank order and random universes in alphabetical order.
  Order cannot matter here. With 10 pairs, max_open 10, one position per pair and stake 150 against a 2,475 tradable
  wallet, no slot or stake is ever contended. On the current 10, the universe net5 equals the sum of the isolated net5
  on all 15 folds.
- **Same pipeline for all three arms.** On the test window, CURRENT, SELECTED and random all replay from the new run's
  tables and bars, and the test tables cover the eligible 20 plus the current 10. `compare` reports CURRENT's wallet
  against the reproduction's per fold as a consistency check. It is not a gate.
- **Tables.** These come from `research/nnnc_framework/signals.fold_table` with the data pairs replaced
  (`history.load_data`, patched only for the call). The strategy keeps config_wf.json's whitelist, so its strict model
  key resolves to the arm's weights, and `tables` refuses if `cache.model_key_of(class)` differs from the record's key.
  Pairs go 5 per pass to bound memory. Values do not depend on the batch: there is no regime gate, and
  `_load_fold_context` turns `aggregate_pairs` off. Trailing tables hold the eligible 20. Test tables hold the eligible
  20 plus the current 10.
- **Bars.** These are rebuilt per run for every needed pair with `cache.build_bars`' own code
  (`feasibility.bars_for`, `clfstudy.load_pair`, from 2022-01-01) from today's download. f00's trailing window starts
  at 2022-01-01, so the bars' rolling rvol warms up over its first bars (the table overlays atr and guard metric, as
  in every replay).
- **Survivorship** (disclosed in the pre-registration): candidates are today's listed pairs.

## Checked before the post-GPU run

Candles cover every needed window, including 64 startup candles, for all 42 pairs the 15 folds need (eligible plus
current). Weights for NNNC_ARO_f00..f14 are present (`saved_data/NNNC_ARO_fNN/*.safetensors`, migrated keys). The
memory use of `tables` has not been measured. Watch the first fold.
