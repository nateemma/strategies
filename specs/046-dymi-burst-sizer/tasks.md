# Tasks: dymi_period burst sizer on the gbb width book (046)

**Input**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/cli.md](contracts/cli.md)

**Tests**: unit tests are included (stake algebra, tag composition and placebo determinism are instrument-critical).

## Phase 1: Setup

- [X] T001 Create the package skeleton `research/burst_sizer/__init__.py`, `research/burst_sizer/tests/__init__.py`
- [X] T002 Constants and paths in `research/burst_sizer/common.py`:
  - FOLDS f00–f14, EARLY f00–f07, LATE f08–f14;
  - RATIO 2, BURST_PERIOD 14, PLACEBO_SEED 46, E0_SHARE_FIXED 0.25;
  - run ids (data-model);
  - `refusals()` (the pre-registration is committed and clean, and every arm record is newer than it);
  - `gate_open()` (reads `research/live_pnl/gate.json`).

## Phase 2: Foundational (blocks all stories)

- [X] T003 [P] Unit tests in `research/burst_sizer/tests/test_mixin.py`:
  - weights `m_hi = 2/(1+s)`, `m_lo = 1/(1+s)`, and capital neutrality `s·m_hi+(1−s)·m_lo = 1`;
  - the `:burst` / `:calm` suffix is appended after `:agree` / `:disagree`;
  - composed stake_weight = burst weight × parent weight on the stripped tag;
  - no double application when WidthSizerMixin is in the MRO;
  - NaN dymi_period counts as calm;
  - the placebo hash is deterministic and has mean ≈ s on 100k draws.
- [X] T004 `BurstSizerMixin` in `NNNC/_burst_sizer.py` (research R2):
  - attributes BURST_SHARE, BURST_WEIGHTS = (2, 1), BURST_SOURCE ∈ {"dymi", "placebo"}, BURST_PERIOD = 14;
  - `MODEL_KEY_IGNORED` / `MODEL_KEY_METHODS_IGNORED` extended;
  - `get_entry_conditions` tags `self._st_tags` rows inside the mask;
  - `stake_weight` composes with the parent's;
  - `custom_stake_amount` applies the weight only without WidthSizerMixin;
  - the placebo uses splitmix64(pair, ts, seed) (R5);
  - no `bot_start`.

  T003 must pass.

## Phase 3: User Story 1 + 2 — sizer and instrument (P1)

**Goal**: bs_free on 15 folds, judged against w_free after the instrument checks.

- [X] T005 [US1] `research/burst_sizer/shares.py`:
  - reads the recorded w_free trades (evaluation.pool) and each trade's dymi_period at its signal bar from
    the 037 cache (`research.indicator_voi.extract.positions` pattern);
  - writes `shares.json`: per-fold s from E0 + earlier folds (expanding), E0 fixed (R3).
- [X] T006 [US1] `research/burst_sizer/build.py`:
  - generates NNNC_BS_FREE, NNNC_BS_FREE_NEUTRAL, NNNC_BS_FREE_PLACEBO, NNNC_BS_FREE_Y22 and
    NNNC_BS_CS_FREE, plus their .json (copied from the base class's, with strategy_name set);
  - per-fold BURST_SHARE via plans;
  - plans `evaluation/folds/plan_{bs_free,bs_neutral,bs_placebo,bs_cs_free,w_free_y22,bs_free_y22}.json`:
    - 15-fold plans cloned from plan_w_free and plan_cs_free (thresholds copied);
    - E0 plans cloned from 044's `research/width_oracle/plans/plan_wx_off_e0.json` fold set;
  - asserts model keys equal NNNC_W_FREE's / NNNC_W_FREE_Y22's / NNNC_CS_FREE's, and WIDTH_CUTS equal.
- [X] T007 [US1] Per-fold share: `BURST_SHARES = {MODEL_TRAIN_TIMERANGE: s}` on the base class, resolved like
  WidthBookMixin's WIDTH_CUTS. The share for a missing key raises, except on E0 classes, whose
  `BURST_SHARE_DEFAULT` = 0.25. No run_folds change.
- [X] T008 [US1] `research/burst_sizer/preregistration.json`:
  - arms, rule (R6), checks (R7), shares source, placebo seed, ratio;
  - the suspension note (R9);
  - label: PROVISIONAL, one era plus descriptive E0; the late half is not blind (045 read it).
- [X] T009 [US1] `research/burst_sizer/run.py`:
  - sequential run_folds per plan (one process);
  - refuses if the prereg is not committed, if the gate is closed without `--user-approved`, or if a
    freqtrade backtest process is running (`pgrep -f "freqtrade backtesting"`);
  - never touches pids 2661 / 41849.
- [X] T010 [US2] `research/burst_sizer/instrument.py`, checks i–v (R7) → `instrument.json`:
  - reads trades with enter_tag and stake from the arm records' result files;
  - compares against w_free's records and 045's `results/trades.feather` plus the 037 cache.
- [X] T011 [US1] `research/burst_sizer/judge.py` → `verdict.json`:
  - `judge_one` for bs_free, bs_placebo vs w_free;
  - the paired IMPROVED test, the 1 pp margin, placebo dominance and the E0 delta;
  - INSTRUMENT_FAILED short-circuits before any P&L read.
- [X] T012 [P] [US1] `research/burst_sizer/tests/test_judge.py`: rule precedence on synthetic judge_one
  outputs (instrument failure wins; IMPROVED required; small margin → INCONCLUSIVE; placebo; E0 < 0 →
  FAIL).

## Phase 4: User Story 3 — placebo and E0 (P2)

- [X] T013 [US3] Placebo and E0 plans and classes covered by T006; the E0 control w_free_y22 uses
  NNNC_W_FREE_Y22 unchanged.
- [X] T014 [US3] The report's E0 section and placebo row (in T016).

## Phase 5: User Story 4 — burst × cs_free (P3, exploratory)

- [X] T015 [US4] The NNNC_BS_CS_FREE arm (T006); judge_one(bs_cs_free, cs_free) and the burst vs ARO-agree
  correlation, reported beside the verdict (not in it).

## Phase 6: Polish

- [X] T016 `research/burst_sizer/report.py` → `report.md` (data-model outputs: per arm and half, stakes,
  realised ratio, capped entries, burst vs calm per trade, 15 bp, correlations) and `research/burst_sizer/README.md`.
- [X] T017 Run `build` and the tests. Commit the code, the prereg and the generated classes and plans,
  staging files explicitly.
- [X] T018 **GATE (user input)**: backtests (T019+) need the 036 gate open or the user's go-ahead (R9).
- [X] T019 `run --arm bs_neutral` → `instrument` (check i). Then the remaining arms, sequentially. Then
  `instrument` → `judge` → `report`.
- [ ] T020 freqtrade lookahead-analysis on NNNC_BS_FREE_f08 (R8).
- [ ] T021 Re-run instrument/judge/report and confirm byte-identical output (FR-013). Run the test suites:
  - `research/burst_sizer/tests`, `utils/tests`, `research/indicator_voi/tests`.

  Confirm nothing under Framework/ changed.
- [ ] T022 Commit the results (explicit staging); memory `project_046_burst_sizer.md` plus a MEMORY.md line.

## Dependencies

T001–T002 → T003–T004 → T005 → T006–T007 → T008 → T009–T012 → T016–T017 → **T018 gate** → T019–T022.
T013–T015 ride on T006 and T016.

## Implementation strategy

Everything up to T017 is buildable and testable now with no backtest. T018 stops for the user.
