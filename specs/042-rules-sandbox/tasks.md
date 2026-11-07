# Tasks: Post-Model Rules Sandbox

**Input**: Design documents from `specs/042-rules-sandbox/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/sandbox.md, quickstart.md

**Tests**: Included. The spec requires a clean-checkout regression test (FR-028, SC-009), and liveness, refusal and lookahead behaviours are themselves requirements.

**Paths** are relative to `user_data/strategies`. Run Python as `PYTHONPATH=.:evaluation ../../.venv/bin/python`. Check `ps` before any inference; one MLX job at a time; never touch pids 2661 or 41849. Stage only the files each task touched, and commit to master in the nested repo.

## Format: `[ID] [P?] [Story] Description`

## Phase 1: Setup

- [ ] T001 Create the package and test directories: `research/rules_sandbox/__init__.py`, `research/rules_sandbox/tests/__init__.py`, `research/rules_sandbox/books/`, `research/rules_sandbox/fixtures/`
- [ ] T002 Update `.gitignore`: add `research/bear2022/tables/`, correct the signal-tables comment from 326 MB to the measured size, and confirm with `git check-ignore` (FR-029)
- [ ] T003 Copy the `rule`, `early`, `late`, `folds` and `min_control_trades` blocks from `research/nnnc_switches/preregistration.json` unchanged into `research/rules_sandbox/screen_rule.json`

---

## Phase 2: Foundational

**Purpose**: Spike, and the pieces every story reads.

- [ ] T004 Feasibility spike (research R9): in `research/rules_sandbox/tests/spike_f00.py`, replay f00 of `w_aro` and `mt2b` by walking the whole window with research R1's order and R2's stake, and print trade match on (pair, entry bar, exit bar) and wallet difference against the records. Below a 90% match (`entries.py::FIDELITY_MIN`), localize the missing mechanic before continuing
- [ ] T005 Add `ENTRY_SCORE: str | None = None` and its `MODEL_KEY_IGNORED` entry to `utils/EntryFramework.py` per contracts C8 (FR-006), and run the model-key audit test
- [ ] T006 Declare `ENTRY_SCORE = "p_buy"` in `NNNC/NNNCStrategy.py` and `ENTRY_SCORE = "p_trading_trade"` in `NNMT/NNMT2Strategy.py`, changing nothing else, and confirm the model key is unchanged
- [ ] T007 Implement `research/rules_sandbox/manifest.py`: canonical `content_hash` (research R10), per-column summaries `{n, nan, min, max, mean}`, `build` and `check` CLIs, and `check_table(table_id, df)` per contracts C9 (FR-027)
- [ ] T008 Add provenance mapping to `research/rules_sandbox/manifest.py` (research R11): map tables to class and seed via `research/nnnc_framework/signals.py` plan maps and bear2022 names; `model_key` from `Framework.ModelKey.locate_for`, or null with `model_key_note`
- [ ] T009 Build `research/rules_sandbox/manifest.json` over all tables in `research/nnnc_framework/signals` and `research/bear2022/tables`, reading `meta.json` without writing it, and report null keys (FR-003, SC-008)
- [ ] T010 Implement `research/rules_sandbox/cache.py` `load_table` per contracts C1: raises `CacheRefused` when there is no manifest entry, on a hash mismatch, on "null or differing model key", and on a window past the last fold's `test_end` when `window="test"` (FR-002, FR-032); UTC-normalise `date`
- [ ] T011 Implement `cache.py build-bars` and `load_bars` in `research/rules_sandbox/cache.py`: per-pair `.npz` under `user_data/data/rules_sandbox/bars/` built with `research.exit_coupling.feasibility.bars_for` plus volume (research R6); `load_bars` reads without importing freqtrade
- [ ] T012 Implement `research/rules_sandbox/snapshot.py`: per plan, write `research/rules_sandbox/books/<book>.json` with every `BookSnapshot` field in data-model.md, including whitelist order and `entry_score`, taking values from the plan's params snapshot and the record's `framework_resolved`, not today's class (research R5), and refuse if `params_sha` differs from the plan. Books: w_aro, w_aro_s2c, cs_aro, cs_aro_hp, wf_aro_g24, wf_aro_a029, sw_aro_gate, sw_aro_gateoff, sw_aro_c2, mt2b, mt2brc, mt2b_e12, mt2brc_e12, y22b, y22brc
- [ ] T013 Add `research/rules_sandbox/tests/test_snapshot.py`: `wf_aro_a029` resolves to 6.5 h grace and `wf_aro_g24` to 24 h; `cs_aro_hp` has its add on, and `cs_aro` off
- [ ] T014 Implement `research/rules_sandbox/books.py`: load snapshots and build the base entry mask per fold, for `kind: recorded` (from `enter_long`, with a check that the guard chain rebuild equals it where the columns allow, as `research/nnnc_framework/entries.py::base_mask`) and `kind: width` (gbb rule plus `bb_width >=` cut, then volume, rvol and guards)
- [ ] T015 Create the fixture in `research/rules_sandbox/fixtures/`: one fold of one strategy (ARO f00), with the bars it needs and its book snapshot, tracked outside the ignored table paths (FR-028), and record its size

**Checkpoint**: Spike read, manifest checks clean, snapshots committed.

---

## Phase 3: User Story 1 - Reusable score cache (Priority: P1)

**Goal**: Per-bar scores and provenance served and verified.

**Independent Test**: `manifest check` passes, and regenerated samples match within 1e-6.

- [ ] T016 [P] [US1] Write `research/rules_sandbox/tests/test_manifest.py`: changed table refused with the table and difference named; missing entry refused; rewriting the same values with another parquet encoding keeps the hash (acceptance 2 and 4)
- [ ] T017 [P] [US1] Write `research/rules_sandbox/tests/test_cache.py`: window past f14 refused; differing model key refused; another fold's table never substituted (acceptance 2 and 3, FR-004)
- [ ] T018 [US1] Add `cache.py score` in `research/rules_sandbox/cache.py`: table sources per contracts C1, one fold per process, exit 3 while more remain, strict model keys, written under `user_data/data/rules_sandbox/tables/` and added to the manifest (FR-004, FR-005)
- [ ] T019 [US1] Add `--startup` to `cache.py score` in `research/rules_sandbox/cache.py` per research R15: keep the startup rows as a `startup` window, and check the same pass's test rows against the existing table within 1e-6 (FR-001)
- [ ] T020 [US1] Add `cache.py tail` in `research/rules_sandbox/cache.py` using `research.head_sizer.signals.two_pass` and `research.nnmt2.pick_mt2t.tail_rows` (research R12), one fold per process (FR-001)
- [ ] T021 [US1] Confirm ARO seed 2 weights exist for all 15 folds, then generate ARO seed 2 tables with `cache.py score --source ARO --seed 2 --one`, one MLX job at a time, and record max difference against seed 1 (above 0 shows seed 2's weights loaded) in `research/rules_sandbox/cache_reproduction.json`
- [ ] T022 [US1] Generate the remaining verification tables, one MLX job at a time: `SW_ARO_GATEOFF` at startup 4096, and startup rows for MT2B seeds 1 and 2 and Y22B (research R8, R15)
- [ ] T023 [US1] Regenerate ARO f00, ARO f14 and MT2B f00 and compare with the tables on disk, max |diff| <= 1e-6; add the result to `research/rules_sandbox/cache_reproduction.json` (FR-003, SC-001)
- [ ] T024 [US1] Generate one validation tail (ARO f00) and test in `research/rules_sandbox/tests/test_cache.py` that its rows end before the fold's test start and carry provenance (FR-001)

**Checkpoint**: Cache works independently.

---

## Phase 4: User Story 2 - Screen a rule in minutes (Priority: P1)

**Goal**: Rule to evaluators' verdict, with no freqtrade.

**Independent Test**: Null rule is byte-identical to control, and one real rule runs through `judge_one`.

- [ ] T025 [P] [US2] Write `research/rules_sandbox/tests/test_replay.py` on the fixture: entry fills next bar's open; one position per pair; `max_open_trades`; entry before exit within a pair and whitelist order across pairs (R1); stake capped by liquidity and wallet, refused under the floors (R2, FR-009); force-exit stamp; zero-trade fold gives no return; warm-up bars with no score produce no entry and are counted; a pair absent from part of the window has no entries there
- [ ] T026 [P] [US2] Write `research/rules_sandbox/tests/test_no_freqtrade.py`: block `freqtrade` in `sys.modules`, then import and run `replay`, `rules`, `records` and `evaluate` on the fixture (FR-008)
- [ ] T027 [P] [US2] Write `research/rules_sandbox/tests/test_rules.py`: null rule byte-identical to control (FR-014, SC-006); no-effect rule flagged INERT (FR-013); unsupported input refused (FR-015); `needs` enforced; source scan finds no pair literals (FR-026); a seed-average bar missing a seed gives no entry and is counted; a deliberately peeking rule is refused and every library rule passes `check_lookahead` (FR-033)
- [ ] T028 [US2] Implement `research/rules_sandbox/rules.py` per contracts C2 with `null`, `volreg_gate`, `rate_cap` (`NNMT/_bear_fixes.py::rolling_cap` logic, window 2880, min 672, over startup then test rows, rates from `research/bear2022/fix_rates.json` by seed key), `width_sizer`, `seed_average`, `atr_take_profit`, `grace` (FR-025), and `check_lookahead` (research R16, FR-033). `rate_cap` and `seed_average` read the book's `entry_score`
- [ ] T029 [US2] Implement `research/rules_sandbox/replay.py` `run` per contracts C3: bar-by-bar walk (R1), wallet and stake (R2, FR-009), exits through `research/exit_coupling/paths.py::replay` with memoised exits (FR-010), ROI suppression on bars after the rule-modified entry mask, liveness counts (FR-013)
- [ ] T030 [US2] Add the held-pair add to `research/rules_sandbox/replay.py` per research R7, in `EntryFramework.adjust_trade_position`'s check order (FR-009), and add a case to `research/rules_sandbox/tests/test_replay.py`
- [ ] T031 [US2] Implement `research/rules_sandbox/records.py` per contracts C4: archive and record fields per data-model.md, `sbx_` tags, `"sandbox": true`, `trades_hash` with the definition in `regime/run_arm.py`, refusal of roots inside the repo (FR-011, FR-012)
- [ ] T032 [P] [US2] Write `research/rules_sandbox/tests/test_records.py`: a root inside the repo is refused; every record is marked; no `sbx_` file exists under `regime/arms` (FR-012, SC-007)
- [ ] T033 [US2] Implement `research/rules_sandbox/evaluate.py` `sandbox_root` per contracts C5, restoring module attributes on exceptions; test in `research/rules_sandbox/tests/test_evaluate.py` that `judge_one`, `halves.split`, `risk.compare` and `bootstrap_delta` run on sandbox records and that the attributes are restored (FR-011)
- [ ] T034 [US2] Implement `research/rules_sandbox/screen.py` per contracts C6: book default by rule kind (FR-024), lookahead check first (FR-033), pass test per FR-031 (`judge_one` PASS on every cached seed, at least 2 seeds, "each half gain MUST also exceed the class's measured gain error" for UNVERIFIED, INCONCLUSIVE and MISSING never pass), `SCREEN` label (FR-021), exit codes, `--mark-near-miss`
- [ ] T035 [US2] Add `screening_log.jsonl` appending to `research/rules_sandbox/screen.py` with the fields in data-model.md, and test append-only behaviour, `CANNOT_PASS_SEEDS` and `INCONCLUSIVE` in `research/rules_sandbox/tests/test_screen.py` (FR-016)
- [ ] T036 [US2] Time one rule over 15 folds x 3 seeds on `mt2b` and write the result to `research/rules_sandbox/timing.json`, profiling if above 10 minutes (SC-003)

**Checkpoint**: A rule can be screened end to end.

---

## Phase 5: User Story 3 - Verified against freqtrade (Priority: P1)

**Goal**: A rating per rule class.

**Independent Test**: Run verification from existing records alone and read the report.

- [ ] T037 [US3] Write and commit `research/rules_sandbox/verification_preregistration.json` BEFORE any full comparison: the 11 rows from research R8 with class, tags, seed and fold ids, confirming each record exists (FR-017); tolerances `trade_match_min` 0.98, `wallet_pp_max` 0.5, `gain_abs_pp` 1.0, `gain_rel` 0.25, `sign_above_pp` 1.0 (FR-018); early f00-f07, late f08-f14; and the spike's f00 arms disclosed as already seen
- [ ] T038 [P] [US3] Write `research/rules_sandbox/tests/test_verify.py`: gain test at its boundaries; sign test only above 1 pp; 2022 row uses its summed window and counts toward the cap rating; any miss, on either side of a row, gives UNVERIFIED; an explained miss does not pass; refuses an uncommitted or changed pre-registration (FR-018, FR-020, FR-030)
- [ ] T039 [US3] Implement `research/rules_sandbox/verify.py` per contracts C7 and the VerificationReport in data-model.md: trade match, per-fold wallet difference, per-fold and per-half gains (FR-019), class ratings (FR-030, SC-005), `gain_error_pp`
- [ ] T040 [US3] Add divergence attribution to `research/rules_sandbox/verify.py`: per unmatched trade, classify wallet contention, pair re-sequencing, fills or other, with size in pp (FR-020, SC-004)
- [ ] T041 [US3] Run verification and write `research/rules_sandbox/verification.json` and `research/rules_sandbox/verification.md`; for any miss, correct only how the replay models freqtrade, justified by the named cause, and record each fix in the report; never change the tolerances (FR-020)

**Checkpoint**: Each class rated; `screen.py` reads the ratings.

---

## Phase 6: User Story 4 - Declared entry score (Priority: P2)

**Goal**: Score rules written once for any model.

**Independent Test**: Byte-identical regression on existing arms.

- [ ] T042 [P] [US4] Write `research/rules_sandbox/tests/test_entry_score.py`: default None; model key unchanged by declaring it; score rule refused when undeclared; one rule definition reads each model's own column (acceptance 2 and 3, FR-006)
- [ ] T043 [US4] Re-run cs_aro and mt2b for 15 folds with `evaluation/run_folds.py` under `sc042_bytecheck_*` tags, one at a time and in the background, and compare `trades_hash` with the records; write `research/rules_sandbox/bytecheck.json` (FR-007, SC-002)

**Checkpoint**: 15 of 15 on both arms.

---

## Phase 7: User Story 5 - Promotion path (Priority: P3)

**Goal**: A screen can't become a claim without confirmation.

**Independent Test**: Walk it on paper with rate cap on mt2b.

- [ ] T044 [US5] Write `research/rules_sandbox/PROMOTION.md`: committed pre-registration first; 15 folds, early and late, `judge_one`; seed 2 before any claim; a delta under 1 pp confirmed on paired runs at further seeds (FR-021, gate 5); number of rules screened on the same folds, read from the log; descriptive 2022 where models exist, otherwise PROVISIONAL and not a finding (FR-022, gate 2); descriptive forward window after f14 where a model covers it, or a statement that none does (FR-032); a declared off-by-default switch with a byte-identical regression (FR-023); adoption is the user's decision; no NNMT claim without an NNMT check (FR-024)
- [ ] T045 [US5] Add `--rules-tried` to `research/rules_sandbox/screen.py`, which prints the count of log lines for the same folds, and test it in `research/rules_sandbox/tests/test_screen.py` (FR-016)
- [ ] T046 [US5] Walk `research/rules_sandbox/PROMOTION.md` with the rate cap on mt2b, write the result to `research/rules_sandbox/promotion_walk.md`, and fix any missing artefact or check; promote nothing

**Checkpoint**: Procedure proven on paper.

---

## Phase 8: Polish

- [ ] T047 [P] Run every scenario in `specs/042-rules-sandbox/quickstart.md` and correct the document where it differs from reality
- [ ] T048 [P] Run the clean-checkout test by cloning into a scratch directory with no tables or weights (FR-028, SC-009)
- [ ] T049 Update `research/rules_sandbox/BRIEF.md` with a pointer to the spec, noting that its acceptance sketch and example tolerances are superseded, and write `research/rules_sandbox/README.md` with results and how to use the sandbox
- [ ] T050 Update project memory with the feature's status and findings: a new `project_042_rules_sandbox.md`, a status pointer in `MEMORY.md`, and the brief memory's status

---

## Dependencies & Execution Order

- **Setup (T001 to T003)** comes first.
- **Foundational (T004 to T015)** blocks all stories. T004 can change the design, so read it before the rest. T005 and T006 come before T012, so snapshots hold the declaration and nothing changes after verification. T007 to T009 share a file and run in order.
- **US1 (T016 to T024)** needs T007 to T011. T021, T022, T023 and T024 are MLX jobs and run one at a time.
- **US2 (T025 to T036)** needs Foundational. NNNC screens need T021's tables, and `rate_cap` needs T022's startup rows.
- **US3 (T037 to T041)** needs US2 and T021 to T022. T037 is committed before T041.
- **US4 (T042 to T043)** needs T005 and T006. T043 is a long job.
- **US5 (T044 to T046)** needs US2 and US3.

### Parallel Opportunities

- Test tasks marked [P] can run together within a phase: T016 and T017; T025, T026 and T027.
- No two MLX or freqtrade jobs run together: T021, T022, T023, T024, T043.

## Implementation Strategy

**MVP**: Setup, Foundational, US1, US2 and US3. The sandbox isn't trustworthy before verification, so US3 is part of the minimum.

**Incremental**: US4 proves score rules move between models with existing arms unchanged. US5 closes the path from screen to adoption.
