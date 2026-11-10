# Tasks: 050 Koopman / DMD

## Phase 1: Setup
- [X] T001 `research/koopman_dmd/` package, `tests/`, `results/.gitignore` (`series/`); `common.py` (049's
  conventions: pairs, eras, warm-up 960, gap flag 16, seed 50, refusals).

## Phase 2: Foundational (US1)
- [X] T002 [US1] `utils/KoopmanDMD.py`:
  - the R2 dictionary builder (causal, carried EMA);
  - the online forgetting EDMD with ridge (R1);
  - per-bar spectrum summaries (R4), projections P_k (R5) and one-step predictions;
  - `run(...) -> (outputs, state)`.
- [X] T003 [US1] `tests/test_koopman.py`:
  - recovery: an AR(2) series with known complex roots, where the returns-only K recovers |λ| within 0.02 and the
    period within 5%;
  - chunked == batch;
  - truncation causality;
  - the conjugate convention.
- [X] T004 [US1] `params.py` (2021 scales, 049's pooling rule) and `baselines.py` (AR1, VR16, RV96, monthly GARCH
  persistence); test that GARCH refits use only data before each month.
- [X] T005 [US1] `series.py`: full K, AR K and the baselines for all 11 pairs → `results/series/`; wall time recorded
  (SC-002).

## Phase 3: US2 visualization
- [X] T006 [US2] `StateFilters/KD_KoopmanPlot.py` (plot only; R7 panels); check SOL 14 days in < 1 min.
- [X] T007 [US2] `unitcircle.py` → `results/unitcircle_<pair>.html`.

## Phase 4: US3 screens
- [X] T008 [US3] `preregistration.json` (R1–R8, dictionary, λ, ρ, seeds, rules); commit **before** T009–T012.
- [X] T009 [US3] `stoprule.py` (R3).
- [X] T010 [P] [US3] `projection.py` (R5).
- [X] T011 [P] [US3] `quantities.py` (R4).
- [X] T012 [P] [US3] `gates.py` (R6).
- [X] T013 [US3] `verdict.py`, `report.py`; tests `tests/test_rules.py` (gate literal rule, projection split side,
  verdict precedence).
- [X] T014 LIVE run; record results here.

## Phase 5: Polish
- [X] T015 Re-run identical; pytest (050 + 049 + 047 + 045); Framework and strategies unchanged; README; memory;
  AGENT_GUIDE row.

## Run notes (2026-11-10)
- **Times:** params; series 129 s for 11 pairs; plot 5 s; unit circle 10 s.
- **Registration:** 61d2bc60.
- **Result:** stop rule false; NO_CANDIDATE.
- **Checks:** recompute identical; 69 tests pass across 045, 047, 049 and 050.
