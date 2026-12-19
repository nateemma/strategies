# Implementation Plan: Binance Global Venue Comparison

**Branch**: none (master) | **Date**: 2026-12-19 | **Spec**: [spec.md](spec.md)
**Input**: Feature specification from `specs/085-binance-global-comparison/spec.md`

## Summary

Run four existing books on Binance global spot prices and costs, next to their binance.us and Kraken results, and publish a re-runnable comparison report linked from the README. The books are g03 and HE2 + S25 (Kraken track), and cs_aro and all3k (binance.us track).

The approach reuses what the Kraken move already built:
- a priced datadir with freqtrade-named feathers (as `kraken_priced`);
- configs that differ only in `datadir` (plus 1-minute detail);
- the 082 classes and plans re-pointed at the new datadir;
- the existing trade readers and Kraken net functions;
- the 077 cash floor.

The new pieces are:
- a checksum-verified downloader and converter for Binance's public archive;
- a Binance global cost function;
- a cost swap;
- a markdown report generator.

The user accepted the spec's judgement calls on 2026-12-19:
- no retraining;
- base-tier 0.10 % fees, with the 0.075 % BNB discount as sensitivity;
- a 1 bp taker spread, with 3 bp as sensitivity.

## Technical Context

**Language/Version**: Python 3.12 (the freqtrade venv `.venv`), zsh runner
**Primary Dependencies**: freqtrade (backtesting with `--timeframe-detail 1m`); pandas; the project's `evaluation/run_folds.py` harness; existing research modules: `research.kraken_hold` (opt1, opt3, f15h), `research.kraken_maker.m1` / `mk`, `research.venue_kraken.tiers`, `research.cash_hurdle.cash`
**Storage**:
- Candles: `user_data/data/binance_global_priced/<SYM>_USDT-{15m,1m}.feather`. These are outside the strategies repo and not committed.
- Manifest and outputs: `research/venue_global/` (committed).
**Testing**: the instrument check per run, before any P&L is read:
- data verification (checksums, continuity, 1m → 15m rebuild);
- logs show the right config, datadir and model key;
- crash holds and BEAR stakes are exact;
- maker-fill share is in range.

Plus a determinism check: re-running on unchanged data reproduces the figures.
**Target Platform**: macOS (Apple silicon), CPU-only backtests beside the live dry-run bots
**Project Type**: research pipeline (CLI module + runner + generated report)
**Performance Goals**: full comparison in about 3 hours of CPU. Each book takes about 10 minutes on f00–f14 at 1m, about 6 minutes on 2022 and about 1 minute on f15, times 4 books and 2 seeds.
**Constraints**:
- never touch the bots or recorders;
- CPU only;
- one GPU trainer at a time (no training here);
- stage files explicitly;
- commit only in `user_data/strategies`;
- public repo: no personal details or local paths in committed files.
**Scale/Scope**:
- 12 symbols, 2021-01 → latest published month;
- about 864 monthly 1m files (about 1.4 GB zipped), plus daily files for the current month;
- 4 books × 3 periods × 2 seeds = 24 runs.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design.*

| Principle | How the design meets it |
|---|---|
| I. Deployment regime | The primary figures are the 2023-26 halves. 2022 and f15 are reported separately. This is a descriptive comparison, not a decision gate, and the report says so. |
| II. Persistence across eras (non-negotiable) | Every book is reported in both halves (early 2023-24, late 2025-26), never only the total. |
| III. Learnability ≠ edge | Only net P&L is reported; no model metrics. |
| IV. Parameters live | The instrument checks that each run used the Binance global datadir and config, the expected model key, and that the crash hold and bear stakes fired. |
| V. Lookahead-clean ≠ realistic | 1-minute detail, venue fees, a taker spread, and maker fills only when the 1m candle trades through the price. Binance's depth makes the volume cap slack, and the report says so. |
| VI–IX | Not applicable: no tuning, no new factor. |
| X. Structural, not per-pair | No pair-specific code. A pair missing on a date is handled by coverage, the same for all pairs. |
| XI. No leakage | No retraining. Models are the books' existing ones, trained on other venues' prices before each test window. Thresholds and width cuts are unchanged. |
| Repo constraints | All code under `user_data/strategies/research/venue_global/`. Nothing in `Framework/`. Explicit staging. Commit to master in the strategies repo only. |

**Result: PASS.** No violations, so Complexity Tracking is empty.

**Post-design re-check (after Phase 1): PASS.** The design adds no new framework code and no training. The two switches (crash flags, 200-day BEAR days) are recomputed on Binance prices by the existing rules, through the existing `FT_CRASH_FLAGS` / `FT_BEAR_BTC` overrides (082 amendment 5).

## Project Structure

### Documentation (this feature)

```text
specs/085-binance-global-comparison/
├── spec.md
├── plan.md              # this file
├── research.md          # Phase 0
├── data-model.md        # Phase 1
├── quickstart.md        # Phase 1
├── contracts/
│   ├── cli.md           # module subcommands + runner
│   └── report.md        # report page layout and required content
└── checklists/requirements.md
```

### Source Code (repository root = user_data/strategies)

```text
research/venue_global/
├── __init__.py
├── data.py          # fetch (checksum-verified), convert (15m + 1m feathers, µs/ms timestamps), verify, manifest
├── books.py         # configs, classes, plans for the 4 books × {f00-f14, 2022, f15}; keys check
├── readout.py       # check (instrument) and results: Binance global net, sensitivity, cost swap, cash floor
├── report.py        # writes docs/BINANCE_GLOBAL.md from results.json + recorded venue results
├── run_global.sh    # one command: data → keys → runs (CPU) → check → results → report → commit
├── manifest.json    # per source file: url, checksum, size, fetched_at, status
└── out/             # flags_A1_global.json, instrument.json, results.json, run log
config/config_wf_global_1m.json, config/config_wf_global_mk_1m.json   # datadir → binance_global_priced, 1m detail
NNNC/*_GL*.py        # generated classes (082 mixins on the books' bases), if a distinct class name is needed
evaluation/folds/plan_gl_*.json
docs/BINANCE_GLOBAL.md   # generated report; README gets one link line
```

**Structure Decision**: one research module, `research/venue_global/`, with four small files and a runner, as in `research/kraken_hold/` and `research/venue_kraken/`. No framework changes.

## Complexity Tracking

None. The Constitution Check passed without violations.
