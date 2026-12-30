# Feature Specification: The best Kraken book as one strategy that also runs dry or live

**Feature Directory**: `specs/124-kraken-book-live` | **Created**: 2026-12-29 | **Backlog**: B49

**Input**: the owner's question, "don't we need the same changes for the other families (ability to dry-run or live run)?", and their
acceptance of B49 on 2026-12-29: "yes, run the bot checks, then start B49".

## Why

The best Kraken book in backtests (HE2+S25+MX with study 104's volatility sizing) exists only as research classes. Its volatility
sizing refuses to run outside a backtest, and three of its numbers were set by hand for each test period. Study 122 solved both
problems for the long side of `NNNC_LongShort`. This feature gives the Kraken book the same treatment.

## User stories

1. **Run the book from a clean copy (P1).** Someone with a Kraken account downloads candles, trains one strategy, backtests it and
   starts a dry run by following written steps, without the research folders.
2. **Trust that it is the same book (P1).** With the hand-set numbers put in, the strategy makes the trades that the research book made.
3. **Know what the learned numbers cost (P2).** The owner sees the book's results with the numbers it learns in training, next to the
   hand-set ones.
4. **Know what is left (P3).** The owner sees which other families' recorded best settings still run in backtests only.

## Requirements

- **FR-001**: One base strategy in `NNNC/`, with these defaults: g03 width book, crash hold, quarter stakes in a Bitcoin bear, maker entries
  with fallback, maker exits with fallback, volatility sizing x 2p (study 104).
- **FR-002**: Crash flag, Bitcoin regime and volatility MUST come from the run's own candles in every mode. In a dry or live run, missing
  or old data MUST give the careful choice (no crash hold, bear stakes).
- **FR-003**: The band-width cut, agree threshold and volatility reference MUST be learned in training and saved with the model. A model
  without them MUST be refused.
- **FR-004**: It MUST NOT read anything from `research/`, nor write there.
- **FR-005**: The files frozen for study 123 (`LongShort/`) MUST NOT change. Existing strategies MUST give identical trades.
- **FR-006**: The running bots, their settings, databases and models MUST NOT be touched. Switching a bot to this strategy is the owner's decision.
- **FR-007**: No pair-specific code. Parameters merge from the parent.
- **FR-008**: No candle from 2026-12-07 on may be used in a backtest before 2027-02-15 (blind fold f16).

## Success criteria

- **SC-001**: With the hand-set numbers, over f00-f14, 2022 and f15, seeds 1 and 2: at least 99.5 % of trades match the recorded
  book by coin and opening time, and at least 99 % of those match in exit time, exit reason and stake (within 0.5 %). Every kind of
  difference is explained.
- **SC-002**: Results with learned numbers are reported for 2022, early, late and f15 beside the recorded ones, with the cash floor.
  This is a description: no setting is chosen from it.
- **SC-003**: In a clean copy, following only the written steps, it trains, backtests and starts a dry run on Kraken.
- **SC-004**: In dry-run mode the volatility sizing, regime and crash flag return the same values as in a backtest on the same candles.
- **SC-005**: One existing Kraken fold gives identical trades before and after.

## Not included

Starting or switching a bot; other families' code; new settings or tuning; real orders.

## Assumptions

- Study 104's sizing is the best Kraken setting we have, though still provisional until f16.
- Learned numbers may differ from the hand-set ones, as on Binance global (late half 20.7 against 30.4 %/yr).
