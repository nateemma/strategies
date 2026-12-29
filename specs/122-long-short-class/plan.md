# Implementation Plan: One strategy that trades long and short

**Spec**: `specs/122-long-short-class/spec.md` · **Backlog**: B44 step 4 · **Date**: 2026-12-29

## Summary

A new family, `LongShort/`, with one base strategy, `NNNC_LongShort`, derived from the NNNC class whose model our best long book
uses. The long side reuses NNNC's entries, sizing and exits. The short side is a separate mixin that takes over every freqtrade
callback for short trades, so no long-side rule can reach them. Numbers now frozen by hand per test period are learned from the
training data and saved beside the model. Our tests run through a small runner in `research/long_short/`.

## Technical context

- Python 3.12 in the repo's `.venv`; freqtrade 2026.9-dev, futures mode, isolated margin, leverage 1.
- **Binance global's API refuses this machine (HTTP 451).** freqtrade needs the exchange's market list even in a backtest. Our runner
  supplies one built from the public archive (names, price steps from the candles), which also covers delisted coins. No block is
  worked around. Consequence: a dry run cannot be tested here (SC-009 is checked up to the first exchange call).
- Data: Binance archive futures candles (15-minute already on disk for all coins; 1-minute to download for the ten long coins) and
  funding. Converted to freqtrade's format under `user_data/data/binance_um/`.
- Models: the 15 walk-forward and the 2022 models of g03, seeds 1 and 2, already trained. No training for our verdict; one short training
  run proves the training path.

## Constitution check

| Principle | How it is met |
|---|---|
| II distant era | 2022, early (2023-24) and late (2025-26) reported separately |
| IV settings are live | each switch must change trades (SC-004); a test per switch |
| V realistic execution | fees, spread, worse stop fills, funding, volume cap on both sides; signals compared on cut-off data |
| VII cheap check first | short side alone is matched to the replay before anything else is run |
| IX orthogonality | weekly correlation of the two sides about 0.1 (118) |
| X no pair-specific code | coins are only listed in the settings file, by side |
| XI no leakage | cut, threshold and volatility reference come from the training span only; the short list only from earlier data |
| Framework agnostic | one generic hook (`training_whitelist`), default unchanged |

## Decisions

- **R1 Which coins are which.** The settings file has `longshort: {long_pairs, short_pairs}`. Start-up refuses a coin in both lists, a
  whitelisted coin in neither, and any market other than Binance futures.
- **R2 Models never see the short coins.** `TrainingEngine.maybe_train` counts the run's coins to know when to train. A new hook
  `training_whitelist()` returns the run's list by default and the long coins here. Short coins skip the model code entirely. The
  model key is worked out with the long coins only.
- **R3 Short exits.** Target: the ROI level freqtrade checks inside a bar, overridden for shorts to the return that equals an 8 % price
  fall after fees. Stop: set once at the fill, 4 % above entry. Time: closed after five days. The long side's take-profit, grace window,
  one-hour minimum hold and "keep while the entry signal is on" rule are bypassed for shorts.
- **R4 Short signal needs 97 days** of 15-minute bars, more than one exchange request returns and more than the model's start-up window. It is
  computed from its own history: stored candles in a backtest, fetched once at start and extended bar by bar when running. The
  model's start-up window is untouched, because it shapes the model.
- **R5 Learned numbers** (`calibration.json` beside the weights): (a) band-width cut = a fixed quantile of band width among eligible bars; (b) agree
  threshold = median buy probability of the entries that pass; (c) volatility reference = the volatility of those entries. Fixed
  quantile chosen so the average matches the frozen cuts. Learned only in the run that trains the model. A model without the file is
  refused, never calibrated on whatever data happens to be loaded.
- **R6 Crash flag and BTC phase** are computed from the run's own candles (long coins; BTC daily), with the same arithmetic as the
  research files. Missing or old data uses the safe default of 091.
- **R7 Research versions stay as they are.** The base has its own copies of small pieces that today read research files; tests prove
  equality. Existing classes are not edited.
- **R8 Lists per period.** The list for a test period is the one 109's rule gives for the period's first month, using earlier data only.
- **R9 Maker exits.** Decided by one run of HE2+S25 with the stronger volatility sizing and no maker exits on Binance global spot, against the
  recorded run with them. Rule: without maker exits is the default if its mean of early and late is at least as high and its 2022
  result is within the goals.

## Structure

```
LongShort/NNNC_LongShort.py + .json   base strategy and its settings
LongShort/_short_side.py              short rule, size and exits
LongShort/_long_book.py               crash hold, bear stakes, volatility sizing, learned numbers
LongShort/README.md                   how to download, train, backtest, run
LongShort/tests/                      unit tests
config/config_longshort.json          both coin lists, futures settings
scripts/longshort_short_list.py       rebuilds the short list
Framework/TrainingEngine.py           the training_whitelist hook (one method, two call sites)
research/long_short/                  data converter, offline market list, runner, checks, pre-registration, verdict
```

## Order and gates

1. Hook and identity check on existing strategies. **Gate:** trades identical.
2. Short side alone against the replay. **Gate:** SC-001.
3. Long side with frozen numbers against the research version on the same candles. **Gate:** identical trades (SC-010).
4. Learned numbers; report the difference.
5. Pre-register, commit, then run both sides and read the verdict (SC-005 to SC-008).
6. Settings file, list command, README, training run in a clean copy.

## Risks

- Runs: 19 periods, two seeds, four check hours. The long side does not depend on the check hour, but sharing one wallet means each is run.
- A list fixed for 90 days may earn less than the monthly lists studied; replayed first, before any backtest.
