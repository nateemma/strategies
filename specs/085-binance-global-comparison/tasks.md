---
description: "Task list for 085 Binance global venue comparison"
---

# Tasks: Binance Global Venue Comparison

**Input**: Design documents from `specs/085-binance-global-comparison/`
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/cli.md, contracts/report.md, quickstart.md
**Tests**: no separate test suite was requested. Verification is the instrument check, the data acceptance checks and the quickstart scenarios, which are tasks below.
**Paths**: relative to the strategies repo root (`user_data/strategies`), except candle files in `user_data/data/binance_global_priced/` (outside the repo, not committed).

## Phase 1: Setup

- [x] T001 Create the package `research/venue_global/__init__.py` (empty, with a one-line docstring naming 085 and the spec path) and the folder `research/venue_global/out/`
- [x] T002 [P] Create the generated-files list in `research/venue_global/__init__.py` docstring. The configs (`config/config_wf_global_1m.json`, `config/config_wf_global_mk_1m.json`, `config/config_wf_global_us_1m.json`) and the `_GL` classes are written by `books build` (T008), so a re-run rewrites them.

## Phase 2: Foundational (data, switches, books; blocks every story)

- [x] T003 Implement `fetch` in `research/venue_global/data.py`:
  - for 12 symbols (ZEC XRP SOL LINK NEAR AAVE AVAX LTC BCH DOT BTC ETH) × {15m, 1m}, monthly files from 2021-01 to the last complete month, plus daily files for the current month up to `--until`, into `user_data/data/external/global_spot/<SYM>USDT/` (15m, existing folder) and `user_data/data/external/global_spot_1m/<SYM>USDT/`;
  - verify each zip against its published `.CHECKSUM` (SHA-256);
  - manifest entry per file in `research/venue_global/manifest.json` with fields url, sha256, bytes, fetched_at, status ∈ `verified | mismatch | missing`. A 404 for a month before the symbol's listing is `missing`, not an error;
  - never re-download a `verified` file; re-verify existing 035 15m zips against their CHECKSUM;
  - exit 1 on any mismatch, naming the file.
- [x] T004 Implement `convert` in `research/venue_global/data.py`:
  - read the zips positionally (12 columns, header row optional);
  - open time in microseconds when > 1e14, else milliseconds (research.md §2);
  - write `user_data/data/binance_global_priced/<SYM>_USDT-15m.feather` and `-1m.feather` (date UTC, open, high, low, close, volume), with missing intervals filled at the previous close and zero volume;
  - acceptance per symbol: bars continuous; 1m rebuilds 15m from traded minutes only on ≥ 99 % of bars; the converted 15m equals study 035's zips on every common bar;
  - write `research/venue_global/out/data.json` (per symbol: first, last, bars, filled share, rebuild match, accepted). Exit 1 if any symbol is refused.
- [x] T005 Implement `flags` in `research/venue_global/data.py`:
  - 079 A1 crash flags on the Binance global 15m closes (reuse `research.kraken_crash.crash.flag_series` with `KRK` pointed at `binance_global_priced`) → `research/venue_global/out/flags_A1_global.json` (same JSON shape as `research/kraken_crash/flags_A1.json`);
  - report the 200-day BEAR-day share per period using `_crash_hold.bear_sets()` with `BTC` = the global BTC 15m feather;
  - write `research/venue_global/out/flags.json`.
- [x] T006 Implement `research/venue_global/data.py` `__main__` dispatch for `fetch | convert | flags`, per contracts/cli.md (exit codes as listed).
- [x] T007 Run `data fetch` (about 1.5 GB; downloads OK'd 2026-12-18), then `data convert` and `data flags`. Record the outcome. If anything is refused, diagnose from data only and fix before any backtest.
- [x] T008 Implement `books.py` in `research/venue_global/books.py`. It writes the three configs: `config_wf_global_1m.json` from `config_wf_krk_1m.json`, `config_wf_global_mk_1m.json` from `config_wf_krk_mk_1m.json`, and `config_wf_global_us_1m.json` from `config_wf.json` plus `timeframe_detail` `1m`. Each has datadir `user_data/data/binance_global_priced`, a header comment naming 085, and asserts exactly one datadir line in its source. It writes one generated subclass `NNNC/<source class>_GL.py` per source class (no attribute changes; logs then go to `<class>_GL_<fold>` files, never the source study's). And it writes 24 plans `evaluation/folds/plan_gl_<book>_<period>_<seed>.json`, books ∈ {g03, he2s25, cs_aro, all3k}, periods ∈ {wf, y22, f15}, seeds 1, 2. Each is derived from its source plan, changing only config, run_id, arm_tag, derived_from and note:
  - g03: wf `research.kraken_maker.mk.SRC[s]`, y22 `y22m_g03_{s}`, f15 `f15m_g03_{s}`; config `config_wf_global_1m.json`;
  - he2s25: wf `kn_he2s25_1m` / `kn_he2s25_1m_2`, y22 `y22m_he2s25_{s}`, f15 `f15m_he2s25_{s}`; config `config_wf_global_mk_1m.json`;
  - cs_aro: wf `cs_aro` (seed via `--seed`), y22 `y22cs_aro`, f15 `f15_cs_aro_{s}`; config `config_wf_global_us_1m.json`;
  - all3k: wf `cs_aro_all3k`, f15 `f15_all3k_{s}`, y22 = a new generated class `NNNC_CS_ARO_ALL3K_Y22` (`NNNC_CS_ARO_Y22` with ALL3K's `STAKE_SCALE` and stake rule, `STAKE_SCALE` in `MODEL_KEY_IGNORED`) on `y22cs_aro`'s folds;
  - keep `validated` only when `foldplan.validate_plan` passes, applying the stress-test exception for 2022 plans as `research/kraken_hold/y22.py` does.
- [x] T009 Implement `keys` in `research/venue_global/books.py`: every gl plan's model key (with its `_GL` class) equals its source plan's key per fold and seed (use `evaluation` helpers as `research/kraken_hold/opt1.keys` / `research/forward_f15/f15._key` do). Print `model keys differing: none` or the list; exit 1 otherwise.
- [x] T010 Run `books build` and `books keys`; the keys must print none.

**Checkpoint**: data accepted, switches built, 24 plans resolve to existing models.

## Phase 3: User Story 1 - Reader sees results on Binance global (P1) 🎯 MVP

**Goal**: every book's Binance global results with caveats, on a GitHub page linked from the README.
**Independent test**: open README → link → the page shows the caveats, data end, run date and the four books on all three venues (quickstart scenario 6).

- [x] T011 [US1] Write `research/venue_global/run_global.sh` (zsh, modelled on `research/kraken_hold/run_f15h.sh`):
  - load `$HOME/.freqtrade_env`;
  - refuse if another research job runs (pgrep pattern incl. `run_f15h[.]sh|run_opt3[.]sh|run_global[.]sh`);
  - `export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1 FT_CRASH_FLAGS=<abs out/flags_A1_global.json> FT_BEAR_BTC=<abs binance_global_priced/BTC_USDT-15m.feather>`;
  - steps: data fetch → convert → flags → books build → keys → 24 `run_folds.py` runs → `readout check` (stop, no P&L on fail) → `readout results` → `report`;
  - log paths scrubbed of home paths;
  - path-limited commit of `research/venue_global/out`, `research/venue_global/manifest.json`, the log, gl plans and results, `docs/BINANCE_GLOBAL.md`, `README.md`, ending with the attribution line.
- [x] T012 [US1] Implement `check` in `research/venue_global/readout.py`. Register the 24 books in `research.kraken_maker.mk.BOOKS` and read trades with `research.kraken_maker.m1.trades`. Per book:
  - each fold log shows its config (`Using config: <cfg> ...`), the datadir `binance_global_priced` (freqtrade takes datadir only from `--datadir`, so the line is checked), and its source plan's model key;
  - liveness: for trades matched by (pair, open time) with the source-venue run, the share with a different open rate is > 0.5 (the candles really are Binance's);
  - no zero-trade book;
  - he2s25: held set == crash entries by `flags_A1_global.json` (read its f-fold hold logs by class name, for wf, y22 and f15 fold ids alike — the 082 amendment 5 lesson), none cut after grace, BEAR stakes exact (`out == max(0.25 × in, min_stake)` to the cent, trade stake within 2 % + 1 cent);
  - maker-fill share within 0.5–1.5 × E2_1m's;
  - write `out/instrument.json`, exit 1 on any failure.
- [x] T013 [US1] Implement `results` in `research/venue_global/readout.py`:
  - refuse unless the instrument passed;
  - Binance global net per trade = `profit_abs − stake × (fee_in + fee_out − 0.002) − stake × spread × taker_legs`, fees 0.10 % (sensitivity 0.075 %), spread 1 bp (sensitivity 3 bp), with maker in-bar entries free of spread;
  - per book and seed: trades per period (constitution gate 6), early and late %/yr (fixed 10k wallet, `research.venue_kraken.tiers.YEARS`), 2022 quarter sum and chained drawdown, f15 90-day total, gross (`profit_abs`) and cost share, cash excess per half (`research.cash_hurdle.cash.add_floor`), `cash_pct` for 2022 and f15, RISK met;
  - write `out/results.json`.
- [x] T014 [US1] Implement `research/venue_global/report.py`, which writes `docs/BINANCE_GLOBAL.md` per contracts/report.md: caveats blockquote first, tested-through and data-through dates (from `out/data.json`) and run date, trades and basis columns, the fee-schedule date, a per-pair data coverage table, the goals line, the Kraken-track and binance.us-track tables, sensitivity, method and data, history link. Other-venue rows come from recorded outputs:
  - Kraken: `research/kraken_hold/out_opt1`, `out_opt3`, `out_f15` verdicts, plus `g03_1m` from `research/kraken_maker` m1;
  - binance.us: the recorded figures in `research/bear2022` and `research/forward_f15/out/verdict.json`, with the basis noted (15m, before live US costs; "n/a" with a reason where missing).
- [x] T015 [US1] In `research/venue_global/report.py`, add the README link line (one line under the main results or venues section) if absent. It must be idempotent.
- [x] T016 [US1] Launch `run_global.sh` with `nohup`, then wait. On an instrument failure: diagnose from trade keys and logs, fix, re-run check, and record the fix in the report's method notes.

## Phase 4: User Story 2 - Cost part vs price part (P1)

**Goal**: split each Kraken-track gap into cost and price.
**Independent test**: for g03 and he2s25, the price part + the cost part = the total gap within 0.1 %/yr (SC-004).

- [x] T017 [US2] In `research/venue_global/readout.py` `results`, add the cost swap for g03 and he2s25, both periods and seeds:
  - Binance global trades at Kraken costs (`research.kraken_hold.opt1.net` with the book's label: maker for he2s25, taker for g03 — the 082 erratum-2 lesson);
  - Kraken trades at Binance global costs;
  - gap = K(K) − G(G) = [K(G) − G(G)] price part + [K(K) − K(G)] cost part;
  - assert the sum matches within 0.1.
- [x] T018 [US2] In `research/venue_global/report.py`, add the cost swap table and the gross / net columns per contracts/report.md item 7.

## Phase 5: User Story 3 - Re-run on new data (P2)

**Goal**: one command refreshes everything. **Independent test**: re-run on unchanged data reproduces `results.json` exactly (SC-003).

- [x] T019 [US3] Keep the tested periods as a list in `research/venue_global/books.py` (`PERIODS = wf, y22, f15`). A new fold (e.g. f16) is added there once its models and source plans exist; the instrument and report pick it up. Make `fetch` incremental (skip verified files, add new months and days, re-verify the current month's daily files) and make `convert` rebuild only symbols whose inputs changed (compare the manifest sha set in `out/data.json`).
- [x] T020 [US3] Determinism check: run `readout results` and `report` twice and confirm `results.json` is byte-identical and the report differs only in the run date line. Record it in `out/determinism.json`.

## Phase 6: Polish & cross-cutting

- [x] T021 Privacy scan: `grep -nE "/Users/|@gmail|<account name>"` over `docs/BINANCE_GLOBAL.md`, `research/venue_global/`, gl plans and the log must find nothing.
- [x] T022 Record the result with the `record-result` skill (and on every later re-run: a dated research log entry with data-through and the headline): a research log row (085, verdict "descriptive comparison", headline figures, folder), PLAN.md and `docs/plan-page.html` recent entries, memory (`project_binance_global_feature.md`, index line). Push after a secret scan.
- [x] T023 Run the quickstart validation scenarios 1–8 (scenario 1 on a copy of one zip in the scratchpad, not the real file) and tick the tasks in this file.

## Dependencies & Execution Order

- Phase 1 → Phase 2 (T003 → T004 → T005; T008 → T009 → T010, T008 also writes the configs; T007 needs T003–T006) → US1 (T011–T016) → US2 (T017–T018 need US1's runs) → US3 (T019–T020) → Polish.
- US2 uses US1's runs and does not add runs. US3 changes only data handling.

## Parallel opportunities

- T001 / T002 with T003.
- T008 / T009 (books) can be written while T007's download runs.
- T014 / T015 (report) can be written while T016's runs execute.

## Implementation strategy

MVP = Phases 1–3 (the data plus the report with Binance global results and the recorded venue rows). Then US2's cost swap and US3's incremental re-run. Commit after each phase. Push after the recorded result (T022).
