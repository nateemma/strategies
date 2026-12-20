# Tasks: Kraken exit post-or-take model

**Input**: Design documents from `specs/088-exit-post-or-take/` (plan.md, spec.md, research.md, data-model.md,
contracts/cli.md, quickstart.md)

**Tests**: one small unit test for the decision boundary (requested by FR-004 / SC-002); the rest are built-in
instrument checks.

Paths are relative to `user_data/strategies`. Python: `PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python`.
Backtests and fetches run CPU-only; never touch bots or recorders; stage files explicitly.

## Phase 1: Setup

- [x] T001 Create `research/exit_pot/__init__.py` and `research/exit_pot/pot.py` with the CLI skeleton (steps
  `decisions | fetch | verify | features | check | screen`, as contracts/cli.md) and constants: SYMS (10 traded
  pairs), window = [time − 30 min, time + 16 min), boundary = time + 60 s, OUT = `research/exit_pot/out`, WIN =
  `user_data/data/external/kraken/pot_windows`
- [x] T002 Add `research/exit_pot/out/` to the module and make sure `user_data/data/external/kraken/pot_windows/` is
  not tracked (it is under `user_data/data`, already outside the strategies repo — verify with `git check-ignore` or
  `git status`)

## Phase 2: Foundational (decisions and labels — blocks every story)

- [x] T003 Implement `decisions` in `research/exit_pot/pot.py`: for MX books `MX1m_s{s}`, `MXy22m_s{s}`,
  `MX_f15m_s{s}` (seeds 1, 2) read trades (`mx.M1.trades`) and events (`mx._events`); one row per custom exit with a
  real order (the post whose `time` equals the fill's `order_time`, else the fallback's `post_time`); exclude posts
  replaced by stop/ROI (count them); outcome `maker` / `fallback` / `same_price_taker` (087 amendment-1 rule,
  `rest._same_price`); fees from `tiers.with_tiers` (`f_maker`, `f_taker`), spread `tiers.SPREAD`; compute
  `post_net_bp`, `take_net_bp`, `saving_bp`, `saving_usd` exactly as data-model.md; `id` =
  `<period>_<seed>_<pair>_<time ISO>` unique; era from the trade (`early`/`late`, `2022`, `f15`); write
  `research/exit_pot/out/decisions.csv`
- [x] T004 In `decisions`, fail unless per book the decision count equals `mx._mech(...)["custom_exits"]` minus
  custom exits without an order, and the reconciliation holds: sum of `amount × (close − fill_price)` over fallbacks
  over `outcome == fallback` rows per period (wf, y22, f15; seed 1 and seed 2) equals that period's
  `fallback_cost_usd` in `research/kraken_mx/out/bound.json` within 1 % (the bound counted 087 same-price cases as
  fills, so they are left out of both)

**Checkpoint**: decisions.csv exists and reconciles.

## Phase 3: User Story 1 — Screen (Priority: P1) 🎯 MVP

**Goal**: PASS / STOP on out-of-sample dollars saved by a post-or-take rule using Kraken signed trade flow.

**Independent Test**: `run_pot.sh` produces `out/instrument.json` (PASS) and, after the pre-registration commit,
`out/screen.json` with a verdict.

### Test

- [x] T005 [P] [US1] Write `research/exit_pot/test_pot.py`: synthetic window; a trade at `time + 59.999 s` is used,
  one at `time + 60 s` is not; features from the full window equal features from the window truncated at the
  boundary; empty decision minute gives `bal_1 = 0`, `empty_1 = 1`

### Data

- [x] T006 [US1] Implement `fetch` in `research/exit_pot/pot.py`: for each unique (SYM, time) in decisions.csv, page
  Kraken `publicGetTrades` (pair `<SYM>USD` market id from ccxt, `since` in ns, `last` cursor) from window start until
  a trade passes the window end; keep rows `[ts float s, price, volume, side, otype, trade_id]` inside the window;
  refuse any window ending after the f15 test end (f16 is not read before 2027-02-15, FR-014);
  write `pot_windows/<SYM>USD/<id>.parquet` only when complete (resumable: skip existing files); retries with sleep on
  errors, ≤ 1 call/s; update `out/manifest.json` (id, rows, first/last ts, sha256, fetched_at; source; counts per
  period; incomplete list). Print progress every 50 windows
- [x] T007 [US1] Implement `verify`: aggregate each window to 1-minute OHLCV and compare with
  `user_data/data/kraken_priced/<SYM>_USDT-1m.feather` (wf, 2022) or `user_data/data/kraken_f15/<SYM>_USDT-1m.feather`
  (f15) on minutes inside the window with feather volume > 0: OHLC relative diff ≤ 1e-6, volume within 1 %; write
  `out/verify.json` (minutes checked, agree share per period, worst examples); fail if agree < 99 %

### Features

- [x] T008 [US1] Implement `features`: per decision, from trades with `ts < time + 60` only: `bal_1`, `bal_5`,
  `bal_15` (`(buy − sell)/(buy + sell)` volume, 0 when none), `lcount_5` (log1p trade count), `vol_15` (std of
  1-minute log returns from print-built closes, forward-filled), `ret_1` (decision minute close/open − 1 from prints),
  `dist_bp`, `is_tp`, `is_time`, `n_trades_15`, `empty_1`; candle-only from the 1-minute feathers: `c_ret_1`,
  `c_range_1`, `c_ret_5`; write `out/features.csv`; missing windows listed with a reason
- [x] T009 [US1] Implement `check`: windows present ≥ 98 % per period; verify PASS; truncation test over every
  decision (rebuild from truncated window; 0 changes); decision count and reconciliation from T004; write
  `out/instrument.json` with `pass`

### Pre-registration and screen

- [x] T010 [US1] Write `research/exit_pot/preregistration.json` (title 088; user quote 2026-12-19/20; label
  PROVISIONAL; question; decisions/labels/features as research.md R4–R6; models R7 with logistic regression primary;
  splits; decision rule; PASS rule R8 verbatim; placebos; reported items; seen_before: 086 diagnostics, 829ceb69
  bound, 087 numbers, minutes-to-fill shares, fetch/verify/instrument outputs (no savings); errata) and commit it on
  its own before `screen` runs
- [x] T011 [US1] Implement `screen`: refuse unless `instrument.json` passes and the pre-registration is committed
  (`git log -- research/exit_pot/preregistration.json` non-empty); seed-1 decisions; for each fit below: StandardScaler + LogisticRegression(C=1) and DecisionTreeClassifier(max_depth=3,
  min_samples_leaf=30) on y = outcome ≠ maker; expected saving = P·mean(saving | fallback) + (1 − P)·mean(saving |
  maker) from the training split; take if > 0; candle-only placebo (same logistic on
  `c_ret_1, c_range_1, c_ret_5, dist_bp, is_tp, is_time`); 10 random placebos with the model's take share
  (sha256(`088|k|id`) uniform); fits are time-ordered and expanding: `fit_a` = 2022 → test 2023–24, `fit_b` =
  2022 + 2023–24 → test 2025–26, `fit_c` = 2022 + walk-forward → test f15 (reported); drop training decisions within
  1 day of the test start; report per model × fit × period: n, take share, $ saved, bp per custom exit, pts/yr
  (`$ / 10,000 / YEARS × 100`; 2022 years = 1), bound share, accuracy; seed-2 decisions re-scored with the seed-1
  models (reported); verdict PASS / STOP per R8; write `out/screen.json`
- [x] T012 [US1] Write `research/exit_pot/run_pot.sh` (zsh; as research/kraken_mx/run_mx.sh): refuse if another
  research job runs; steps decisions → fetch → verify → features → check, stop on failure; `screen` only if the
  pre-registration is committed; commit `research/exit_pot/out` + code path-limited with the attribution line; log
  paths made relative (no home paths)

**Checkpoint**: verdict recorded; STOP ends the feature (skip to Phase 7).

**Result 2026-12-20: STOP** (out/screen.json, 33837f3f): early −0.55 pts/yr (threshold +0.14), late +1.17 (met) but below the candle-only placebo (+1.47). Phases 4–6 (T013–T019) are not started: they are gated on a PASS.

## Phase 4: User Story 2 — Backtest arm (Priority: P2) — GATED: only after PASS

- [ ] T013 [US2] Write `research/exit_pot/preregistration_arm.json` (arm vs MX, rule KEPT = both halves, both seeds,
  2022 risk; instrument = 086/087 checks + no future trades + decision agreement ≥ 99 % + take share 1–99 %) and commit
- [ ] T014 [US2] Build the arm's feature sidecar in `research/exit_pot/arm.py` by iteration: start from the MX
  decisions' features; run the arm (a decision without features posts, as MX, and is logged `missing`); fetch the
  missing windows with T006's fetcher; re-run; at most 3 passes; the instrument requires 0 missing on the final pass
- [ ] T015 [US2] Fit per-fold models (decisions that closed before the fold's test start; 2022 decisions count as
  history for f00) and save them to `research/exit_pot/models/<fold>.json` in `research/exit_pot/arm.py`
- [ ] T016 [US2] Implement `NNNC/_pot_exit.py` (mixin on the MX class: in `custom_exit_price`, look up features by
  (pair, decision minute), score the fold's model, return the close (take, taker) or the post (MX); log every decision
  to `research/exit_pot/sidecar/`), generate classes/plans/runner `research/exit_pot/run_arm.sh` like
  `research/kraken_mx/mx.py`, smoke on f14, run, check, verdict

## Phase 5: User Story 3 — f16 secondary book (Priority: P3) — GATED: only after KEPT

- [ ] T017 [US3] Add an amendment to `research/kraken_hold/preregistration.json` naming the book, its rule vs MX and
  g03, its models (fitted on data before f16), env overrides, and every number seen; commit before 2027-02-15

## Phase 6: User Story 4 — Live path (Priority: P3) — GATED: only after KEPT

- [ ] T018 [US4] Write `research/exit_pot/LIVE_PATH.md` (decision moment, one REST trades call since now − 30 min,
  features as T008, staleness limit 120 s, default post, logging; how live decision time differs from the backtest's
  1-minute resolution)
- [ ] T019 [US4] Implement `research/exit_pot/parity.py`: second independent fetch of recorded windows + the live
  feature code path; ≥ 99 % of decisions equal within 1e-9; list safe-default cases; write `out/parity.json`

## Phase 6b: Option 1 — candle-only rule as an f16 book (user decision 2026-12-20: "yes, option 1")

After the screen STOPPED, the user chose to test 088's candle-only placebo form (+1.47 points/yr on 2025–26) on f16
instead of building a walk-forward arm (the walk-forward has been used for this question).

- [x] T022 [US3] Fit the candle-only rule once on all seed-1 decisions before f16 and freeze it in
  `research/exit_pot/models/candle_frozen.json` (`research/exit_pot/candle.py fit`; sha256 recorded)
- [x] T023 [US3] Implement `NNNC/_pot_exit.py` (CandlePotMixin on the MX class: score the decision minute's candle,
  take = limit at the close, else the MX post; log every decision) and the class / smoke plan generator in
  `research/exit_pot/candle.py build`
- [x] T024 [US3] Mechanics smoke on f14 seed 1 (P&L not read): logged decisions re-scored offline agree 100 %, take
  share 1–99 %, no MX post at a take minute, take exits sell at the decision close (`research/exit_pot/out/candle_smoke.json`)
- [x] T025 [US3] Amendment 8 in `research/kraken_hold/preregistration.json` (book HE2+S25+MXC, rule PASS_MXC vs MX,
  instrument, seen_before), committed before 2027-02-15
- [ ] T026 [US3] On or after 2027-02-15: build the f16 MXC class from the f16 MX class, run with the f16 books, check,
  read (per amendments 6–8)
- [x] T027 [US4] Live path for the candle-only rule (`research/exit_pot/preregistration_shadow.json`, `shadow.py`,
  `run_shadow.sh`): parity A PASS (100 % take agreement on 3,248 pre-f16 decisions), mid-minute timing B 82 %, dry-run
  exits shadow-scored without outcomes (f16 amendment 9); re-run as the bot adds exits
- [ ] T028 [US4] After the f16 verdict: amend to compute the shadow decisions' outcomes (post fill / saving)

## Phase 7: Polish & recording

- [x] T020 Record the verdict: row in `docs/RESEARCH_LOG.md` (Open / Closed), project memory topic file + index line,
  commit path-limited, secret scan, push (standing OK for recorded results)
- [ ] T021 Run quickstart.md scenarios 1–3 again from a clean shell and tick this file

## Dependencies & Execution Order

- Phase 1 → Phase 2 → US1 (T005 can run any time after T001). Inside US1: T006 → T007 → T008 → T009 → T010 → T011;
  T012 wraps them.
- US2 needs US1 PASS; US3 and US4 need US2 KEPT; Phase 7 after the last verdict reached.

## Parallel Opportunities

- T005 (unit test) beside T003/T006; T007 and T008 both read windows and can be written in parallel (same file, so
  written sequentially, run in either order); T018 can be drafted while US2 runs.

## Implementation Strategy

MVP = US1: one cheap screen that ends in PASS or STOP. A STOP is a complete, recorded result (constitution: negative
results carry equal weight). Phases B–D are only planned until a PASS / KEPT unlocks them.
