# Implementation Plan: Width-Expansion Oracle on the gbb Width Book

**Branch**: `044-width-expansion-oracle` (spec dir; commits to master) | **Date**: 2026-11-09 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/044-width-expansion-oracle/spec.md`

## Summary

Ask whether knowing that Bollinger band width will expand over the next 24 bars
(`bw[t+24]/bw[t] > k`) would improve the gbb width book (`NNNC_W_FREE`), and only if it would, how much
forecast skill that takes and whether a causal forecaster has it. 043's `LeakOracleMixin` is reused with two
generic additions (a `census` mode that blocks nothing, and an optional per-signal noise scale). A new
study package `research/width_oracle/` imports 043's generic rule code and adds the width book's plans
(copies of `plan_w_free` and the 2022 `plan_y22cs_aro_rv`, on existing weights only), the census and k,
a two-arm ceiling gate, and, only if the gate passes, 043's noise ladder, persistence/HAR/logistic
predictors and the verdict. Details: [research.md](research.md).

## Technical Context

**Language/Version**: Python 3.12 (repo `.venv`)

**Primary Dependencies**: freqtrade (upstream, untouched), pandas, numpy, scikit-learn, TA-Lib; the
NNNC model stack (existing weights, inference only)

**Storage**: sinks under `user_data/data/leak_oracle/<class>/` (not committed); JSON results, k,
calibration and pre-registration under `research/width_oracle/` (committed); generated arm classes
`NNNC/NNNC_W_FREE_WX_*.py`, `NNNC/NNNC_W_FREE_Y22_WX_*.py` and their `.json` params (gitignored)

**Testing**: pytest (`utils/tests`, `research/leak_oracle/tests` unmodified, `research/width_oracle/tests`),
plus freqtrade runs for byte identity, refusal and model keys

**Target Platform**: macOS / Apple Silicon, local

**Project Type**: research study inside the strategies repo

**Performance Goals**: ≈ 4.5 min per arm (15 folds + 4 quarters). Gate = 3 arms ≈ 15 min. Ladder, if
reached: ≈ 68 arms ≈ 5 h

**Constraints**: one heavy job at a time; never touch pids 2661 / 41849; no training; off byte-identical;
no Framework/ edits; 043 results must reproduce unchanged

**Scale/Scope**: 12 pairs × 15m; 981 width-book trades over 15 folds, 876 in 2022

## Constitution Check

*GATE: checked before Phase 0 and re-checked after Phase 1.*

| Principle | How this plan complies |
|---|---|
| I. Deployment regime | The gate and the verdict need late (f08–f14) as well as early and 2022; full-history is never the headline |
| II. Distant era (NON-NEGOTIABLE) | E0 = 2022, four quarters. It is DESCRIPTIVE (the Y22 weights were trained on 2023–26), which is stated. The model only feeds exit-side columns, identically in every arm, so off/perfect stay paired |
| III. Learnability ≠ edge | The gate is P&L after costs. A predictable target (volatility) is exactly the case this principle warns about: the gate asks first whether knowing it pays, and persistence is the baseline any model must beat |
| IV. Liveness | Off byte-identical to the w_free records (trades hash, every fold); census trades == off trades; perfect ≠ off with 100% bit-1 entries; model-key hash per fold == reference |
| V. Realistic | BaseStrategy liquidity cap active; fee + 5 bp/side slippage (15 bp sensitivity) |
| VI. Diagnose before tuning | No tuning; k from the census median, fixed before any P&L; logistic C fixed |
| VII. Validate cheaply | The two-arm ceiling gate runs before the 68-arm ladder |
| VIII. One space at a time | No search |
| IX. Orthogonality | N/A: no factor is added to a book |
| X. No per-pair code | k, noise and σ are uniform across pairs |
| XI. No leakage in evaluation | Predictors train on candidates dated < test_start − 24 bars; scalers fitted per window on training rows; the null control checks the pipeline |
| Repo boundary / Framework | Only `utils/LeakOracle.py`, `NNNC/`, `research/width_oracle/` and specs change; nothing under Framework/ or the outer repo |

Re-check after Phase 1: unchanged; no violations, nothing to justify.

## Project Structure

### Documentation (this feature)

```text
specs/044-width-expansion-oracle/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/leak_oracle_api_v2.md
├── checklists/requirements.md
└── tasks.md            # /speckit-tasks
```

### Source Code

```text
utils/LeakOracle.py                     # + census mode, + sigma_fn, + MODEL_KEY_IGNORED
utils/tests/test_leak_oracle*.py        # + tests for the additions (existing tests unchanged)
NNNC/NNNC_W_FREE_WX.py (+ .json)        # leaked-signal registration + oracle base (committed)
NNNC/NNNC_W_FREE_Y22.py (+ .json)       # 2022 width book, f14 cut (committed)
NNNC/NNNC_W_FREE_Y22_WX.py (+ .json)    # its oracle base (committed)
NNNC/NNNC_W_FREE*_WX_<tag>.py (+ .json) # generated arms (gitignored)
research/width_oracle/
├── README.md
├── common.py            # paths, eras/windows, prereg gate (reuses leak_oracle.common helpers)
├── preregistration.json
├── generate.py          # arm classes + plans, model-key assertion
├── sweep.py             # run_folds per plan; failed unless DONE n/n
├── census.py            # census.json, k.json, census == off check
├── cells.py             # per arm × era cells, model-key hashes
├── gate.py              # gate.json
├── calibrate.py         # magnitude k per nominal BA (043 solver)
├── features.py          # causal width/vol features
├── predictors.py        # persistence, har, logistic, null; replay bits
├── verdict.py           # 043 rule + gate + persistence condition
├── report.py            # report.md
├── instrument.json      # byte identity, refusal, liveness, keys
└── tests/
```

**Structure Decision**: a sibling package to `research/leak_oracle/`, importing its generic functions
(R1). 043's files are not modified.

## Complexity Tracking

No constitution violations.
