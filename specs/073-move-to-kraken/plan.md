# Implementation Plan: Move to Kraken (073)

**Branch**: `develop` (solo repo) | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/073-move-to-kraken/spec.md` (rev 2, CPU-first)

## Summary

Re-establish every venue-specific conclusion on Kraken before any live use, in compute order: Phase A (CPU, beside the
m1 GPU job) data foundation, frozen-model reads at Kraken's real volume tiers and wallets, frozen-model operating-point
re-tunes (threshold share, TP floor, maker entries), the venue-findings register and the history store; Phase B (GPU)
queued behind every active chain: Kraken-native fold models, label-threshold re-tune, re-confirmation of Phase A picks,
a mainline Kraken model for the dry-run; Phase C (time-gated) cost model and dry-run.

## Technical Context

**Language/Version**: Python 3.12 (project .venv), zsh chain scripts

**Primary Dependencies**: freqtrade (backtesting, data), ccxt 4.5.77 (public Kraken endpoints), MLX (inference on CPU via
FT_MLX_DEVICE=cpu; training on GPU in Phase B), pandas/numpy, scikit-learn (059 screen)

**Storage**: feather candles, jsonl.gz depth records, JSON plans/verdicts (existing harness layout)

**Testing**: pytest (unit tests for the new mixin, fee-tier reader, forward overlap check); harness validity checks
(datadir line, VOID rule) on every arm

**Target Platform**: macOS Apple Silicon (single machine shared with the m1 GPU job and two dry-run bots)

**Project Type**: research harness extensions + study scripts

**Performance Goals**: a frozen-model book pair (control + arm, 15 folds) in <= 10 min CPU; no measurable slowdown of
m1 (CPU jobs run `nice`, one at a time)

**Constraints**: one heavy job at a time; never touch pids 2661 / 41849; no edits to existing configs; no edits to
research/flh or research/fld source while m1 runs (cache keys); never Binance global API or a VPN; pre-register before
computing; explicit git staging

**Scale/Scope**: 10 current pairs (+ Kraken-listed subset of the 199 candidates for the universe screen), 3 reference
books + NNNC_MLX, 15 folds, 2 wallets, 2 entry types

## Constitution Check

| Principle | How 073 complies |
|---|---|
| I Deployment regime | late half (2025-26) read separately and decisive alongside early; Kraken fees at the tier actually reached |
| II Persistence (NON-NEGOTIABLE) | every reading requires BOTH halves |
| III Learnability != edge | 059 screen is descriptive; adoption only on backtest P&L |
| IV Parameters live | candle-only arms must show the new datadir and must not equal the control (VOID rule); maker arm must change fills |
| V Realistic execution | fee tiers from the published schedule; THROUGH fill rule; depth-based costs in Phase C replace the 2 bp assumption |
| VI Diagnose before tuning | Story 2 diagnosis (gross/trade vs round trip) motivates the re-tune spaces |
| VII Validate cheaply | Phase A frozen-model CPU checks gate the Phase B GPU spend |
| VIII One space at a time | threshold -> TP floor -> maker k, each locked before the next |
| IX Orthogonality | n/a (no new factor) |
| X No per-pair code | mixins and readers are pair-agnostic |
| XI No leakage | thresholds re-picked on each fold's training window only; native models on purged fold windows |

Gate: PASS. Post-design re-check: PASS (no violations; no Complexity Tracking entries).

## Project Structure

### Documentation (this feature)

```text
specs/073-move-to-kraken/
├── plan.md  research.md  data-model.md  quickstart.md  tasks.md
└── checklists/requirements.md
```

### Source Code

```text
research/venue_kraken/          # study code: remote_zip, convert, forward, audit, tiers, books, retune, findings,
                                #   fld_kraken, run_*.sh (CPU chains), run_phase_b.sh (GPU queue), pre-registrations
research/live_pnl/depth_recorder.py   # --venue kraken (done)
utils/MakerEntryMixin.py        # default-off custom_entry_price offset (R3)
utils/HistoryStore.py           # local 15m store + updater (R5)
NNNC/*_KRK.py *_BUS.py *_KN.py  # thin twins (own names, own records)
config/*_krk*.json *_50k*.json  # new config copies only
```

**Structure Decision**: extend the existing research harness (evaluation/, regime/run_arm.py) and keep all 073 study
code under research/venue_kraken; framework additions are strategy-agnostic mixins in utils/.

## Complexity Tracking

None.
