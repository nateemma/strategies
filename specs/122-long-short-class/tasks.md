# Tasks: One strategy that trades long and short

**Input**: plan.md, spec.md. A box is ticked only when its check has passed.

## Phase 1: Foundations
- [x] T001 Baseline trades of existing strategies (one NNNC fold, one Kraken-book fold) saved before any shared change
- [x] T002 `training_whitelist()` hook in `Framework/TrainingEngine.py`; rerun T001 and compare (SC-002, FR-016)
- [x] T003 Data converter: futures candles, funding and mark prices to freqtrade format
- [x] T004 Offline market list and runner in `research/long_short/`

## Phase 2: Short side (User Story 1)
- [x] T005 `LongShort/_short_side.py`: signal; equal to `su.signal` on all coins, and on cut-off data (SC-003)
- [x] T006 Exits, size and callback bypasses for shorts, with unit tests
- [x] T007 Short lists per test period (R8); replay the rule on them against monthly lists
- [x] T008 Short-only backtest matched to the replay (SC-001) **GATE**

## Phase 3: Long side (User Story 2)
- [x] T009 `LongShort/_long_book.py` with hooks for frozen numbers
- [x] T010 Long only, frozen numbers, spot candles: identical to the research version (SC-010) **GATE**
- [x] T011 1-minute futures candles for the ten long coins; long only on futures, reported beside spot
- [x] T012 Learned numbers (R5): quantile choice, calibration file, refusal without it; difference reported

## Phase 4: Both sides (User Story 3)
- [x] T013 Maker-exit test (R9)
- [x] T014 Pre-registration committed, including the shifted-signal comparison and the refused-trade count
- [x] T015 Runs: both sides, long only, short only; instrument check; verdict (SC-005 to SC-008)

## Phase 5: For other people (User Story 4)
- [x] T016 Settings file, short-list command, README
- [x] T017 Train, backtest and start in a clean copy, following only the README (SC-009, as far as this machine can go)

## Phase 6: Switch (User Story 5)
- [x] T018 Sell a long on a short signal: on against off
- [x] T019 Every setting shown to act (SC-004); record, log, pages

Notes on what passed: T017/SC-009 up to starting a dry run, which this machine cannot test (Binance global refuses it). T012: the learned cut averages 0.0975 against 0.1033 for the hand-set ones; the long side makes 6.2 / 42.3 / 20.7 with learned numbers against 3.1 / 46.6 / 30.4. T019: all 14 settings change the trades.
