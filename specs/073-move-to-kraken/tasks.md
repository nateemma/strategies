---
description: "Task list for 073 Move to Kraken"
---

# Tasks: Move to Kraken (073)

**Input**: `specs/073-move-to-kraken/` (spec rev 2, plan, research, data-model, quickstart)

**Tests**: unit tests for the new mixin, fee-tier reader and forward overlap check (plan: Testing); every arm also passes
the harness validity checks (datadir line, VOID rule).

**Execution order (FR-018)**: Phase A (CPU now) -> Phase B (GPU, queued after m1 / 069 / 068 / 071 chains) -> Phase C
(time-gated). Within a phase, stories in priority order. One backtest / heavy job at a time.

## Phase 1: Setup

- [X] T001 Record Kraken Pro's fee schedule (retrieved 2026-11-22) in research/venue_kraken/fees_20261122.json (a44d6ce7)
- [X] T002 Write and commit the Phase A pre-registration research/venue_kraken/preregistration_phaseA.json (tier/wallet read, 4a re-tune spaces and rules, audit, findings register rules) BEFORE any Phase A result is computed (a44d6ce7)

## Phase 2: Foundational

- [X] T003 Range-read archive members and convert to feathers: research/venue_kraken/remote_zip.py, research/venue_kraken/convert.py (072)
- [X] T004 Pass a config-declared datadir to freqtrade in regime/run_arm.py (eae9228a)
- [X] T005 Default-off CPU device switch FT_MLX_DEVICE=cpu in NNNC/NNNClassifierMLX.py (eae9228a)
- [X] T006 [P] Unit tests: research/venue_kraken/tests/test_tiers.py (tier lookup, trailing-30d notional) and utils/tests/test_maker_entry.py (offset price, default off) -- 2 + 6 pass

## Phase 3 (Phase A): User Story 1 - Kraken data foundation (P1)

**Independent test**: audit.json lists coverage, fill share, zero-volume share and stale-print comparison per pair; depth record complete.

- [X] T007 [US1] Kraken depth recorder (--venue kraken, 29 pairs) in research/live_pnl/depth_recorder.py, scripts/depth_recorder.sh (3db5be0b)
- [X] T008 [US1] Forward extension from Kraken public trades with archive-overlap check in research/venue_kraken/forward.py -- fetched to 2026-11-23 (raw /Trades ns cursor, 76360f8b); forward_check.json all 12 ACCEPTED (18ed55d6)
- [X] T009 [P] [US1] Stale-print / data audit Kraken vs binance.us in research/venue_kraken/audit.py -> research/venue_kraken/audit.json (feaec7b6)
- [X] T010 [P] [US1] Kraken candles for the Kraken-listed subset of the 070 candidates (range-read) in research/venue_kraken/universe.py -> user_data/data/kraken_universe/ (152 of 199 in the archive, 150 listed now; 1.23 GB range-read of 9.55 GB; data to 2026-09-30)

## Phase 4 (Phase A): User Story 2 - Frozen-model re-checks (P1)

**Independent test**: every book has per-half %/yr at its own tier, both wallets, taker and maker; datadir ok, not VOID.

- [X] T011 [US2] Reference books on Kraken candles + same-device controls: research/venue_kraken/books.py, run_books.sh (5e186b9b)
- [X] T012 [US2] Tier reader (trailing-30d notional -> tier; taker and maker fee) in research/venue_kraken/tiers.py (feaec7b6)
- [X] T013 [US2] $50k twins for cs_aro and cs_aro_all3k: config/config_wf_krk_50k.json, config/config_wf_50k.json, NNNC/*_K50.py / *_B50.py, plans in evaluation/folds/ (feaec7b6)
- [X] T014 [US2] Run the $50k twins (research/venue_kraken/run_50k.sh) and read all books with tiers.py -> research/venue_kraken/verdict_tiers.json -- done 2026-11-22 15:49 (cs_aro_all3k_50k NO/NO: late taker -15.96, maker -8.91 %/yr)
- [X] T015 [US2] 059 screen on Kraken (run_fld.sh, done 2026-11-22 21:12: 13 early passes, 0 late confirmed) and the Kraken-vs-binance.us comparison research/venue_kraken/fld_compare.py -> fld_compare.json/.md (binance.us late-confirms raw8_xa/range_hit_h8, Kraken none; Kraken own AUC higher, late realised CIs span 0)

## Phase 5 (Phase A): User Story 4a - Fee-aware re-tune on frozen models (P2)

**Independent test**: each space selected on early folds with the selection committed before the late read.

- [X] T016 [US4] utils/MakerEntryMixin.py (default-off custom_entry_price = signal close x (1 - k bp), new long entries only) with THROUGH-rule offline re-check in research/venue_kraken/maker.py (reads first-entry prices from the result zips; also reports the marketable share -- limit >= entry open -- as disclosure). Not yet exercised in a freqtrade backtest (that is T019)
- [X] T017 [US4] Space (a) threshold agree share {0.5,0.4,0.3,0.2} for cs_aro on Kraken (retune.py, run_phaseA.sh, 2026-11-22): v50 selected early (15.38 vs 14.35 %/yr, d13167d8), late -1.51 vs current -3.31 but not > 0 -> NOT confirmed; current value carried into space (b)
- [X] T018 [US4] Space (b) cexit_take_profit {0.022 (current), 0.03, 0.04} per preregistration_phaseA.json b_take_profit (this line said {1%,1.5%,2%}; corrected 2026-11-23, the pre-registration governs): research/venue_kraken/retune_bc.py, run_phaseA_bc.sh (2026-11-23): tp30 selected early (15.46 vs tp40 15.15, current 14.35; 9479c9bc), late -1.90 vs current -2.55 but not > 0 -> NOT confirmed (tp40 late -0.49, not eligible); 0.022 carried into (c)
- [X] T019 [US4] Space (c) maker k {0,5,10} bp after (b) is locked (retune_bc.py, run_phaseA_bc.sh, MakerEntryMixin; entry-price audit 1.00 both arms, e59bd1e3): early THROUGH net mk10 12.59 / mk5 11.00 vs current (k 0, taker) 14.35 -> does NOT replace (ea14db44); late disclosure mk10 -1.09 / mk5 -2.10 vs -2.55. THROUGH keeps 98-99% of touched entries; 27-42% marketable; 34-40 fewer early trades than k 0

## Phase 6 (Phase A): User Story 5 - Venue-specific findings (P3)

- [X] T020 [US5] Findings register research/venue_kraken/findings_register.json + research/venue_kraken/findings.py (063 gap screen CHANGED, stale prints CHANGED, liquidity cap CHANGED, all3k RETIRED, 065/068 gap sizer + rvol guard + 070 PENDING; "absent"/"sign reverses" operationalised after the inputs were read -- disclosed)
- [X] T021 [P] [US5] Cross-venue gap IC with Kraken in place of binance.us, existing local candles only, in research/venue_kraken/gap.py -> results_gap/screen.json (ran at the end of run_phaseA.sh 2026-11-22: T1 present both eras, PROMISING false)
- [X] T022 [P] [US5] rvol guard pass rate and liquidity-cap binding share, Kraken vs binance.us, in research/venue_kraken/guards.py -> guards.json (cap binds on 63-74% of cs_aro entries on binance.us vs 12-14% on Kraken; volume>0 gate passes 61-68% vs 93-99% of bars; rvol>2 at entry 31-36% vs 12-17%; reference books run the rvol guard off)
- [X] T023 [US5] 070 stage 1 liquidity screen on Kraken volume (uses T010) in research/venue_kraken/universe.py -> universe_stage1.json (rule unchanged: 6-9 of the current 10 in each fold's top 20 vs 5-7 on binance.us; 12-16 of 20 shared; 20th pair 0.2-1.6M USD/day vs 7-63k; 50 pairs ever eligible, 20 never top-20 on binance.us)

## Phase 7 (Phase A): User Story 7a - History store (P4)

- [X] T024 [US7] utils/HistoryStore.py (seed from feathers, append from Kraken OHLC with overlap check) + scripts/history_store.sh -- store + tests built; seeding the live tail waits for T008 (archive ends 09-30, Kraken OHLC tail starts ~11-15)

## Phase 8 (Phase B, GPU, queued): Stories 3, 4b, 7b

- [X] T025 Phase B pre-registration research/venue_kraken/preregistration_phaseB.json (native models, label threshold, re-confirmation) (097a6433)
- [X] T026 [US3] Kraken-native twins *_KN with DATA_VENUE key attribute (NNNC/NNNC_ARO_KN.py, NNNC/NNNC_CS_ARO_KN.py) + training plans evaluation/folds/plan_kn_*.json (097a6433, feaec7b6)
- [X] T027 GPU queue research/venue_kraken/run_phase_b.sh: waits until the m1 matrix and the 069 / 068 / 071 chains (and anything they launch) have exited, then trains T026 and re-runs the books; started detached (feaec7b6; queued 2026-11-22 15:35, pid in run_phase_b.log)
- [ ] T028 [US4] Label-threshold re-tune (gbb MIN_BUY_GAIN 0.02 -> {0.03, 0.04}) native retrains, appended to run_phase_b.sh -- in run_phase_b.sh
- [ ] T029 [US4] Re-confirm Phase A picks (T017-T019) on native models, appended to run_phase_b.sh -- appended after Phase A confirmations
- [ ] T030 [US7] Mainline Kraken model (/USD names) for the dry-run, appended to run_phase_b.sh -- appended after B2

## Phase 9 (Phase C, time-gated)

- [ ] T031 [US6] Kraken cost model / capacity once >= 4 weeks of kraken1 depth (opens ~2026-12-20): research/venue_kraken/cost.py
- [ ] T032 [US7] Kraken dry-run bot (config copy of config/config_kraken_dryrun.json, own port, own db) + live-vs-backtest agreement check

## Phase 10: Polish

- [ ] T033 Update project memory and research/venue_kraken/README.md with readings and how to re-run

## Dependencies

T001-T002 before any Phase A result; T012 before T014; T016 before T019; T017 -> T018 -> T019 (one space at a time);
T010 before T023; T025-T026 before T027; T027 before T028-T030; T031 gated by date; T032 after T024 and T030.

## Parallel opportunities

T006, T009, T010, T021, T022 touch different files (but runs are executed one at a time on CPU).

## Implementation strategy

MVP = Phase A Stories 1-2 (data + frozen reads at real tiers), then 4a; Phase B starts automatically when the GPU frees.
