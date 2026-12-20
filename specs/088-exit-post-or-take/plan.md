# Implementation Plan: Kraken exit post-or-take model

**Branch**: `088-exit-post-or-take` (spec folder; commits go to master) | **Date**: 2026-12-20 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/088-exit-post-or-take/spec.md`

## Summary

At each MX exit post (086), decide post or take using Kraken signed trade flow from the minutes before the decision.
Phase A (this plan's build): fetch Kraken public trade windows around every recorded decision, verify them against
the 1-minute bars, build decisions + labels from the 086 sidecar (087 amendment-1 rule), build no-lookahead features,
and run a pre-registered screen (logistic regression and a shallow tree; time-ordered splits; judged on dollars and
bp saved per custom exit, converted to points per year; random and candle-only placebos) ending in PASS or STOP.
Phases B–D (backtest arm, f16 amendment, live path) are built only after a PASS and are planned here at outline level.

## Technical Context

**Language/Version**: Python 3.12 (the freqtrade `.venv`)

**Primary Dependencies**: pandas, numpy, scikit-learn 1.9 (LogisticRegression, DecisionTreeClassifier,
StandardScaler), ccxt (raw `publicGetTrades`, as `research/venue_kraken/forward.py`), pyarrow; project modules
`research.kraken_mx.mx` / `rest` (decisions, sidecar events, Kraken net), `research.venue_kraken.tiers` (fees, spread,
period years), `research.cash_hurdle.cash` (floor, reported only)

**Storage**: files. Trade windows → `user_data/data/external/kraken/pot_windows/<SYM>USD/<decision-id>.parquet`
(not committed; hashed in the manifest). Committed outputs → `research/exit_pot/out/` (manifest, verify, decisions,
features, screen, instrument JSON/CSV)

**Testing**: built-in checks run by the runner (verify, no-lookahead truncation test, label reconciliation with the 086
verdict); a small pytest file for the feature builder's boundary rule

**Target Platform**: macOS (Apple silicon), CPU only

**Project Type**: research module + CLI (`python -m research.exit_pot.pot <step>`)

**Performance Goals**: fetch ≈ 1,700 windows at ≤ 1 public call per second (≈ 1–2 hours, resumable); screen in minutes

**Constraints**: no lookahead (trades strictly before the decision minute ends); no keys; never touches the bots or
recorders; one trainer at a time is not affected (no GPU); f16 window not read; public repo — no home paths

**Scale/Scope**: 10 traded pairs; decisions: walk-forward ≈ 1,050 custom exits (seed 1), 2022 ≈ 490, f15 ≈ 90

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How this plan complies |
|---|---|
| I. Deployment regime | Primary verdict on the late half (2025–26), early half reported; both must pass the threshold |
| II. Distant eras (NON-NEGOTIABLE) | Three eras: 2022 (training only), 2023–24 and 2025–26 (each tested by a model fitted only on earlier eras; both must pass); f15 reported |
| III. Learnability ≠ edge | PASS judged on dollars saved after Kraken fees, never on AUC/accuracy (reported only) |
| IV. Parameters live | Take share must be 1–99 %; the arm's decisions must match the screen's (≥ 99 %) |
| V. Realistic execution | Labels use 086's Kraken net (tiered fees, 2 bp taker spread); the arm runs at 1-minute detail |
| VI. Diagnose before tuning | The 829ceb69 bound and 087 localised the loss to the first minutes after the decision; no tuning here |
| VII. Validate cheaply | Phase A is the screen; STOP ends the feature before any backtest |
| VIII. One space at a time | Fixed small feature set and two model forms with fixed settings (logistic C = 1; tree depth 3, 30 per leaf); no hyperparameter search |
| IX. Orthogonality | Candle-only placebo: the flow model must beat a model with only candle information |
| X. No per-pair code | Same features and model for all pairs; pair is not a feature |
| XI. No leakage | Scaler and model fitted on the training split only; splits time-ordered and expanding (2022 → 2023–24; 2022–24 → 2025–26); every training decision closes (≤ 16 min after its decision) before the test period starts — purge: training decisions within 1 day of the test start are dropped |
| Repository constraints | Code under `research/exit_pot/`; commits only in `user_data/strategies` on master; explicit staging |
| Quality gates | Pinned windows (fold dates); 3 eras; realistic costs; liveness (take share); trade/decision counts reported |

No violations. Complexity tracking not needed.

## Project Structure

### Documentation (this feature)

```text
specs/088-exit-post-or-take/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/cli.md
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code

```text
research/exit_pot/
├── __init__.py
├── pot.py                       # CLI: decisions | fetch | verify | features | check | screen
├── preregistration.json         # written and committed before `screen`
├── run_pot.sh                   # decisions → fetch → verify → features → check → screen → commit
├── test_pot.py                  # boundary rule and truncation test on a synthetic window
└── out/                         # committed: manifest.json, decisions.csv, verify.json, features.csv,
                                 #   instrument.json, screen.json
user_data/data/external/kraken/pot_windows/   # fetched trades (not committed; hashes in out/manifest.json)
```

Phase B (only after PASS): `NNNC/_pot_exit.py` (mixin on the MX class: reads per-fold model + precomputed feature
sidecar keyed by (pair, decision minute); posts or takes), `research/exit_pot/arm.py`, `preregistration_arm.json`,
`run_arm.sh`. Phase C: amendment in `research/kraken_hold/preregistration.json`. Phase D:
`research/exit_pot/LIVE_PATH.md` and `parity.py`.

**Structure Decision**: one research module, like `research/kraken_mx/` and `research/venue_global/`; the backtest
never calls the network (features are precomputed and looked up), so backtests stay reproducible.

## Phases

- **A. Screen** (build now): decisions → fetch → verify → features → instrument check → pre-registration commit →
  screen → record (research log, memory, push).
- **B. Arm** (if PASS): pre-register; mixin; features for every candidate decision minute in all folds; per-fold models
  fitted on decisions closed before the fold's test start (2022 decisions count as history for f00); runs on f00–f14,
  2022, f15 × seeds 1, 2; 086/087 checks + decision agreement; verdict vs MX.
- **C. f16** (if KEPT): amendment before 2027-02-15.
- **D. Live path** (if KEPT; design doc may be written earlier): REST trades since now − 30 min at the decision,
  staleness limit 120 s, default post; parity on recorded windows.

## Complexity Tracking

None.
