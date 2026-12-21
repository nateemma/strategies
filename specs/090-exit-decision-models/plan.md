# Implementation Plan: Kraken exit-decision models (take-profit, time exits, the 24-hour cut)

**Branch**: `090-exit-decision-models` (spec folder; work committed to master) | **Date**: 2026-12-21 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/090-exit-decision-models/spec.md`

## Summary

For each of three exit rules on HE2 + S25 + MX, a screen asks whether a simple model, fitted only on earlier data,
chooses "hold" vs "exit as the rule says" better than the rule. Labels come from study 089's committed runs (book vs
rule-off, matched trade by trade, pair-consistent), so the screen needs no backtests. Inputs are facts known at the
decision minute from the 1-minute candles and the trade's own history. Fits expand fold by fold with a 10-day gap.
Each decision point gets PASS or STOP against random-hold placebos at the same hold share; a backtest arm (Phase B),
the f16 amendment (C) and the live path (D) follow only for points that pass.

## Technical Context

**Language/Version**: Python 3.12 (the freqtrade venv, `../../.venv/bin/python`)

**Primary Dependencies**: pandas, numpy, scikit-learn (logistic regression, decision tree); repository helpers
`research.exit_bound.xb` (089 books, matching), `research.kraken_mx.mx` (books, Kraken net, sidecar events, period
readouts), `research.exit_pot.pot` (088 decision-minute conventions), `NNNC/_crash_timing.py` (crash flags) and
`NNNC/_crash_hold.py` (BTC 200-day regime)

**Storage**: files: inputs are committed 089/086 result JSONs and sidecars plus 1-minute feathers in
`user_data/data/kraken_priced` and `user_data/data/kraken_f15`; outputs CSV/JSON in `research/exit_dec/out/`

**Testing**: pytest (`research/exit_dec/test_dec.py`): truncation test on synthetic bars, pair-consistent accounting on
a hand-built example, fold-embargo rule

**Target Platform**: macOS, CPU only (beside the running bots and any GPU queue; `AGENT_ALLOW_PARALLEL=1`)

**Project Type**: research module with a CLI and a runner script

**Performance Goals**: the screen runs in minutes (≈ 3,000 decisions × 2 seeds; three small model types per fold)

**Constraints**: no network; no backtests in Phase A; never touch the running dry-run bot or the recorders; f16 data
not read; public repository (plain words, no home paths)

**Scale/Scope**: seed 1 decisions: walk-forward TP 715, TIME 320, CUT 111; 2022 TP 310, TIME 155, CUT 48; f15 TP 64,
TIME 23, CUT 19; 10 traded pairs

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How this plan complies |
|---|---|
| I. Deployment regime | Both halves must pass; the late half (2025–26) is the nearest regime and is reported first |
| II. Distant eras (NON-NEGOTIABLE) | Three eras: 2022 (training only), 2023–24 and 2025–26, each tested only by models fitted on earlier data; PASS needs both test halves; f15 reported |
| III. Learnability ≠ edge | PASS is points/yr gained after Kraken fees (089's net); accuracy reported only |
| IV. Parameters live | Hold share per fold must be 1–99 % for the point to count as acting; reported beside training hold share |
| V. Realistic execution | Labels are backtest outcomes at 1-minute detail with Kraken tiered fees and MX maker exits (089) |
| VI. Diagnose before tuning | 089 localised the ceilings per decision point; no tuning, fixed model settings |
| VII. Validate cheaply | Phase A is a screen on existing outputs; STOP ends that decision point |
| VIII. One space at a time | One fixed feature set, fixed settings (logistic C = 1; tree depth 3, 30 per leaf); each decision point screened separately |
| IX. Orthogonality | State-only and candle-only models are reported beside the full model; any arm must beat random holds at the same share |
| X. No per-pair code | Pair is not a feature; one model per decision point for all pairs |
| XI. No leakage | Expanding per-fold fits; a training decision counts only if its whole outcome (held path and blocked trades) closed ≥ 10 days before the fold's test start; scaler and model fitted per fold on training decisions only |
| Repository constraints | Code under `research/exit_dec/`; commits only in `user_data/strategies` on master; explicit staging |
| Quality gates | Fold windows from the plan files; three eras; realistic costs; liveness (hold share); counts reported |

Disclosed (not a violation): the 2022 trades were chosen by signal models fitted on 2023–26. Their exit outcomes are
price paths, not model outputs, but the set of trades is shaped by later data (same as 088). Recorded in the
pre-registration.

No violations. Complexity tracking not needed.

## Project Structure

### Documentation (this feature)

```text
specs/090-exit-decision-models/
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
research/exit_dec/
├── __init__.py
├── dec.py                     # CLI: labels | features | check | screen
├── preregistration.json       # written and committed before `screen`
├── run_dec.sh                 # labels → features → check → (refuses unless prereg committed) screen → commit
├── test_dec.py                # truncation, pair-consistent accounting, embargo
└── out/                       # committed: labels.csv, labels_info.json, features.csv, features_info.json,
                               #   instrument.json, screen.json
```

Phase B (only for PASS points): `NNNC/_exit_dec.py` (mixin on the MX class; reads frozen per-fold models and computes
the same facts from the backtest's own data), `research/exit_dec/arm.py`, `preregistration_arm.json`, `run_arm.sh`.
Phase C: amendment in `research/kraken_hold/preregistration.json`. Phase D: `research/exit_dec/LIVE_PATH.md`,
`parity.py`.

**Structure Decision**: one research module like `research/exit_pot/`, reading 089's books through `xb.use(v)`.

## Phases

- **A. Screen** (build now): labels (reproduce 089) → features (truncation test) → instrument → pre-registration
  commit → screen → record (research log, memory, push).
- **B. Arm** (PASS points only): pre-register; mixin; per-fold frozen models; runs f00–f14, 2022, f15 × seeds 1, 2;
  instrument (086/089 checks + choice agreement with the screen ≥ 99 %); tiers vs MX and placebos.
- **C. f16** (if KEPT): amendment before 2027-02-15.
- **D. Live path** (if KEPT): facts from the bot's own candles and trade records; parity on recorded data.

## Complexity Tracking

None.
