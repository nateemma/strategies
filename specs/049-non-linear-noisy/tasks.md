# Tasks: 049 non-linear-noisy

**Input**: spec.md, plan.md, research.md (R1–R9), literature.md, data-model.md, contracts/cli.md
**Tests**: required for the library (FR-002) and the screen rules.

## Phase 1: Setup
- [X] T001 `research/nonlinear_noisy/` package + `tests/`. `results/.gitignore` (`filters/`, `*_parts/`).
- [X] T002 `research/nonlinear_noisy/common.py`:
  - paths, PAIRS (10 + BTC), FIT_RANGE 2021, FIT_MIN_DAYS 90, WARMUP 960, GAP_WARMUP 96;
  - eras (045's), SEED 49, N_SHIFTS 1000;
  - `refusals()` (043 prereg gate + 047 busy check).

## Phase 2: Foundational — the library (US1, P1)
- [X] T003 [US1] `utils/StateFilters.py`: the filters of R1, the `Rolling` wrapper and `bar_index`. Done; full history 0.1–2.8 s, one-candle ~0.01 ms.
- [X] T004 [US1] `research/nonlinear_noisy/tests/test_state_filters.py`: chunked == batch, truncation, EMA equivalence, pykalman, TV beta, Rolling, bar_index units (23 passing).
- [X] T004b [US1] Test (analyze A3): starting a Kalman-family filter mid-history (bar 1000) converges to the full run within 1e-6 relative by the end of the 960-bar warm-up. The regime filters' decay is measured and reported.
- [X] T005 [US1] `research/nonlinear_noisy/params.py`: the R2 MLE fits (Nelder–Mead, ≤ 300 evaluations) on 2021 for qualifying pairs; log-median for the rest; defaults and fallback flags → `results/params.json`. Test `tests/test_params.py`: a fit recovers known q/r on a simulated local-trend series within a factor of 2, and uses no bar ≥ 2022-01-01.
- [X] T006 [US1] `research/nonlinear_noisy/series.py`: every filter per pair over the full cache history with params.json → `results/filters/<pair>.feather`; warm-up and gap flags (R3); wall time per pair recorded (SC-002).

## Phase 3: US2 — visualization (P1)
- [X] T007 [US2] `StateFilters/SF_FilterPlot.py` (+ `__init__`-free group dir, a json with `strategy_name`): plot-only IStrategy using `StateFilters.Rolling` per pair, with the R8 main overlay, panels and `plot_config`. It never sets entry or exit. Check: `scripts/plot_strat.sh … StateFilters SF_FilterPlot SOL/USDT` for 14 days in < 1 min.
- [X] T008 [US2] The frontier page is produced by `frontier.py` (T010) as `results/frontier.html`.

## Phase 4: US3 — screens (P2)
- [X] T009 [US3] `research/nonlinear_noisy/preregistration.json`: R4–R9 rules, families and grids, quantities, gates, baselines, seeds, controls, pass rules, the fit summary. Commit **before** T010–T013 read any statistic.
- [X] T010 [P] [US3] `frontier.py` (screen a, R4) → `results/frontier.json` + `frontier.html`. Test: on a synthetic sine + noise, EMA lag rises with span, and KF level ≡ EMA at equal gain.
- [X] T011 [P] [US3] `projection.py` (screen b, R5) → `results/projection.json`; reuses 047 `events.json`, `stage0.json`, `stats`, and `stage3.score`.
- [X] T012 [P] [US3] `quantities.py` (screen c, R6) → `results/quantities.json`; reuses 047 `stage1.score` with deciles of fwd_ret(24); controls first (INSTRUMENT_FAILED if they fail).
- [X] T013 [P] [US3] `gates.py` (screen d, R7) → `results/gates.json`; 045 `stage3.score` with side 1.
- [X] T014 [US3] Tests `tests/test_screens.py`: the frontier lag/false-crossing counting on a constructed series; the gate pass rule (every era; must beat the baselines' E0 gain); the quantity bit (median, matched only).
- [X] T015 [US3] `verdict.py` + `report.py` → `results/verdict.json`, `report.md`. The first section answers claims 1–3 and lists the leads (SC-005).
- [X] T016 LIVE: params → series → frontier → projection → quantities → gates → verdict → report; record the numbers here.

## Phase 5: Polish
- [X] T017 README; re-run byte-identical (wall excepted, SC-004); pytest nonlinear_noisy + crossing_voi + indicator_voi; Framework/ and strategies unchanged.
- [X] T018 Commit (explicit paths); memory `project_049_non_linear_noisy.md` + MEMORY.md line; AGENT_GUIDE table row and a note on `utils/StateFilters.py` (the rolling filter API).

## Dependencies
- **Order**: T001–T004 (done) → T002 → T005 → T006 → T007 (needs params) ∥ T009.
- **Commit** T009 → T010–T013 (parallel files, sequential runs) → T014–T015 → T016 → T017–T018.

## Run notes (2026-11-10)

- **Parameters:** 27 s. The MLE finds r ≈ 0 and q_vel ≈ 0, so the trend family is span-tuned (R2 amendment).
- **Series:** 95 s for all 11 pairs.
- **Plot:** SOL, 14 days, in 5 s.
- **Registration:** 641f7f95.
- **Screens:** frontier 182 s; the others under 1 min each. Verdict NO_CANDIDATE; claims 1–3 all fail.
- **Fix during the run:** frontier.py had a read-only-array bug under pandas copy-on-write (code only, no rule change).
- **SC-004:** recompute identical, wall times excepted.
