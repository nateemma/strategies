# Tasks: 048 blind forward check of the 046 burst sizer

## Phase 1: Setup
- [ ] T001 Create `research/burst_forward/` (`__init__.py`, `tests/__init__.py`) and `common.py`:
  - WINDOW = ("2026-09-07", "2026-11-10"), CONFIG = config_wf_b150w;
  - ARMS = {fwd_neutral: bs_neutral_b150w, fwd_width: w_free_b150w, fwd_sizer: bs_free_b150w, fwd_placebo: bs_placebo_b150w};
  - SEED = 48, N_BOOT = 10_000, MIN_BURST = 5;
  - `refusals()` = leak_oracle prereg gate + JWT env + 046 `run.busy()`.

## Phase 2: Foundational
- [ ] T002 [P] Test `tests/test_dymi.py`: R3 formula vs 037 cache `base:dymi_period < 14` over 2026-06-01 → 09-06 on all 10 pairs, agreement ≥ 99.9%.
- [ ] T003 [P] Test `tests/test_reading.py`: the R4 rule on synthetic paired trades (CONSISTENT / INCONSISTENT / INCONCLUSIVE incl. < 5 bursts); bootstrap determinism (seed 48).
- [ ] T004 `research/burst_forward/dymi.py`: `burst_flags(trades)`, the R3 formula from the raw 15m files (makes T002 pass).
- [ ] T005 `research/burst_forward/build.py`: four forward plans from the b150w plans (R1), with `model_source` set; asserts fold_has_model and model key == the f14 class's; writes `evaluation/folds/plan_fwd_*_b150w.json`.

## Phase 3: User Story 1 (P1) 🎯
- [ ] T006 [US1] `research/burst_forward/preregistration.json`: the R1–R6 rules, the power statement, the arms and their plan files, data audit values; commit with code **before** T008.
- [ ] T007 [US1] `run.py` (sequential: neutral, width, sizer, placebo); `instrument.py` (R5 → instrument.json); `analyze.py` (R4 → reading.json).
- [ ] T008 [US1] LIVE: build → run (under `zsh -ic`) → instrument → analyze; record the numbers here.

## Phase 4: User Story 2 (P2)
- [ ] T009 [US2] Mechanism table (R6) in `analyze.py`; `report.py` → `report.md` (power caveat first, reading, arms, instrument, mechanism, 15 bp).

## Phase 5: Polish
- [ ] T010 README; re-run analyze (byte-identical); pytest burst_forward + burst_sizer; `git status` shows no change to Framework/ or strategies.
- [ ] T011 Commit (explicit paths); update memory 048 + 046; **remind the user: 047 is waiting at analyze → build.**

Dependencies: T001 → T002–T005 → T006 (commit) → T007 → T008 → T009 → T010 → T011.
