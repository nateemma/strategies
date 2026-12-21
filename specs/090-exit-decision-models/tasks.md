# Tasks: 090 exit-decision models

**Input**: `specs/090-exit-decision-models/` (spec, plan, research, data-model, contracts/cli.md, quickstart)
**Tests**: requested by the spec (truncation, pair-consistent accounting, embargo) — written before the code they test.

## Phase 1: Setup

- [x] T001 Create `research/exit_dec/__init__.py` and `research/exit_dec/out/`

## Phase 2: Foundational

- [x] T002 Write `research/exit_dec/test_dec.py`: (a) truncation — facts from synthetic 1-minute bars are identical
  when bars after the allowed bar are removed, for both the TP/TIME rule (open ≤ t) and the CUT rule (open < c);
  (b) pair-consistent gain on a hand-built example (a held trade blocks a later same-pair trade that is itself a
  decision; the blocked trade is skipped and its net counted in the label); (c) embargo — a decision whose
  `known_at` is within 10 days of a fold start is excluded from that fold's training
- [x] T003 Implement in `research/exit_dec/dec.py`: `allowed_bars(bars, t, point)`, `facts(...)` (R3),
  `chooser_gain(decisions, hold_mask)` (R2 time-ordered per fold and pair), `train_mask(decisions, start)` (R4); make
  T002 pass

## Phase 3: User Story 1 — screen (P1)

**Goal**: PASS / STOP per decision point. **Independent test**: quickstart steps 1–6.

- [x] T004 [US1] `labels` in `research/exit_dec/dec.py`: for each point, period, seed, load base and rule-off books
  via `research.exit_bound.xb`, match, compute exit/hold nets, blocked trades, label, known_at, decision minute (R1:
  MX post minute from `mx._events` for TP/TIME; close − 1 min for CUT); write `out/labels.csv`; reproduce 089's
  pair-consistent bound (≤ 0.01 point/yr) → `out/labels_info.json`
- [x] T005 [US1] `features` in `research/exit_dec/dec.py`: facts for every decision from the 1-minute feathers
  (`kraken_priced`, `kraken_f15`), crash flags (`_crash_timing.episode_starts`), BTC regime (`_crash_hold.bear_sets`,
  f15 with its own BTC file); truncation test on ≥ 200 decisions per point → `out/features.csv`,
  `out/features_info.json`
- [x] T006 [US1] `check` in `research/exit_dec/dec.py`: labels reproduce, rows complete or listed, truncation 0,
  embargo audit → `out/instrument.json`
- [x] T007 [US1] Write and commit `research/exit_dec/preregistration.json` (alone) before `screen` exists in a run:
  question, labels, facts, splits, models, hold rule, placebos, PASS rule, reported items, seen_before (089 numbers,
  088 lesson), disclosure (2022 trade set from later-trained models)
- [x] T008 [US1] `screen` in `research/exit_dec/dec.py`: refuses unless instrument PASS and prereg committed and clean;
  per point, per fold: expanding fits (R4), primary logit + reported models (R5), placebos (R6); per half gains,
  hold shares, ranks, share of ceiling, conditions, verdict → `out/screen.json`
- [x] T009 [US1] `research/exit_dec/run_dec.sh` (labels → features → check → screen → path-limited commit); launch
  with nohup; then record (research log, memory, push after a secret scan)

## Phase 4: User Story 2 — arm (P2) — GATED: only for points with PASS

- [x] T010 [US2] Pre-register `research/exit_dec/preregistration_arm.json`; mixin `NNNC/_exit_dec.py` on the MX class
  (frozen per-fold models; facts from the backtest's own data; model key unchanged); `research/exit_dec/arm.py`
  (build, keys, check incl. choice agreement ≥ 99 % with the screen, verdict with tiers); `run_arm.sh`; run, record

## Phase 5: User Story 3 — f16 and live path (P3) — GATED: only for a KEPT arm

- [x] T011 [US3] Amendment to `research/kraken_hold/preregistration.json` before 2027-02-15 (frozen model hashes)
- [~] T012 [US3] (note written: research/exit_dec/LIVE_PATH.md; parity joins backlog B18) `research/exit_dec/LIVE_PATH.md` + `research/exit_dec/parity.py` (≥ 99 % choice agreement on
  recorded pre-f16 decisions; the running bot untouched)

## Dependencies

T001 → T002 → T003 → T004 → T005 → T006 → T007 → T008 → T009 → (PASS) T010 → (KEPT) T011, T012.
No [P] tasks: one module file, sequential.

## MVP

Phase 3 (the screen). Phases 4–5 exist only if it passes.
