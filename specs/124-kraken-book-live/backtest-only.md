# What still runs only in backtests (T008)

Read from the code on 2026-12-29; updated 2026-12-30 after feature 125, which gave the width books learned numbers (`NNNC_BinanceUS`, `NNMT_Width`,
`NNPredict_Width`). "Learned" means: worked out by a training run and saved beside the model, as `NNNC_Kraken` and
`NNNC_LongShort` now do (`LongShort/_calibration.py`). None of the settings below is changed by feature 124.

## Needs only its numbers learned at training

These read nothing a running bot lacks. Their numbers were set by hand for each test period, keyed by its training dates.

| Family | Setting | Where | With new training dates today |
|---|---|---|---|
| NNNC | burst sizer's share | `NNNC/_burst_sizer.py` | stops with an error |
| NNMT | signal-head sizer and vetoes | `_signal_sizer.py`, `_head_veto.py` | not tried |
| NNPredict | volatility (ATR) sizer's cut, other than the band-width filter | `NNPredict/_atr_sizer.py` | plain stakes, with a warning in the log |

## Needs an input that no running bot produces

| Family | Setting | Missing input |
|---|---|---|
| NNNC | market-depth sizer (`_depth_sizer.py`) | market-wide order-book depth; the recorders collect it, but nothing passes it to a strategy |
| NNNC | score filter and score sizers (`_score_filter.py`, `_score_sizer.py`, `_combo_sizer.py`) | score tables made offline; with no score a bar is kept, so a missing table for a pair filters nothing |
| NNNC | rolling sizer (`_rolling_sizer.py`) | reference tables made offline; its Bitcoin switch reads a data file |
| NNPredict | second tilt of the ATR sizer (`R_SOURCE = "table"`) | a table made offline |
| NNMT | rank cap (`RankCapMixin`) | the other pairs' scores of the same candle; live they would be one candle old |

## Not worth porting as they stand

Crash guard, crash exposure, crash timing, exit variants, exit decisions and post-or-take (`NNNC/_crash_guard.py`, `_crash_expo.py`,
`_crash_timing.py`, `_exit_variant.py`, `_exit_dec.py`, `_pot_exit.py`) are research arms. None is part of a current best book.

## Already works in a dry run

The base strategy of every family, crash hold, bear stakes, maker entries and maker exits, and (with feature 124) the Kraken book's
volatility sizing and learned numbers. With feature 125, the width books of NNNC (binance.us), NNMT and NNPredict; NNMT's also needs its stake
scaler's model fitted first (`NNMT/README.md`).
