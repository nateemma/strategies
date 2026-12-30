# Feature Specification: the binance.us width books learn their own numbers

**Feature Directory**: `specs/125-learned-width-numbers` | **Created**: 2026-12-30 | **Backlog**: B51

**Input**: the owner accepted B51 on 2026-12-30: "Learned band-width cut and thresholds for the binance.us, NNMT and NNPredict width books.
Also make NNPredict's volatility sizer say so when it has no cut: today it silently uses plain stakes."

## Why

Each family's best width book needs numbers that we set by hand for each test period. With other training dates the NNNC and NNMT books stop with
an error, and the NNPredict book silently trades every signal at the plain stake. Study 124 solved this for Kraken.

## Requirements

- **FR-001**: One strategy per family that learns its numbers in training and saves them beside the model: `NNNC_BinanceUS` (from
  `NNNC_CS_ARO_ALL3K`: cut and agree threshold), `NNMT_Width` (from `NNMT_LR_RI_CS`: the same two) and `NNPredict_Width` (from
  `NNP_TGT_RAW16_BWF_B150`: the band-width filter's cut). All settings but these numbers stay as they are.
- **FR-002**: A model without the file is refused, not run with defaults.
- **FR-003**: `_atr_sizer.py` logs a warning, once, when its training dates have no entry in the cuts. An entry that is `None` on purpose stays quiet.
- **FR-004**: The learning rules are 124's, unchanged: cut = 0.9 quantile of band width over the bars the entry rule allows; threshold = median buy
  probability over the training entries. NNPredict: median band width over the training signals, its study's rule. Nothing is tuned here.
- **FR-005**: `LongShort/` stays unchanged (frozen for study 123). Existing strategies give identical trades. No pair-specific code.
- **FR-006**: No candle from 2026-12-07 on is used before 2027-02-15. The running bots are not touched.

## Success criteria

- **SC-001**: With the hand-set numbers put in, the new classes repeat the trades of the existing classes in every test period.
- **SC-002**: Results with learned numbers are reported beside the hand-set ones for each half, with the cash floor. A description: nothing is chosen from it.
- **SC-003**: Each class trains from nothing on a short span, writes its numbers, backtests, and starts a dry run.

## Not included

The burst sizer, the NNMT signal-head sizer and vetoes, new settings, starting or switching a bot.
