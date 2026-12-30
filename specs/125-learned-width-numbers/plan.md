# Plan

- NNNC and NNMT: `LongShort/_calibration.py`'s `CalibrationMixin` is used as it is, in front of the existing classes. The NNMT class gets an empty
  `SIZER_THRESHOLDS`, which would otherwise override the learned threshold.
- NNPredict: `LearnedCutMixin` in `NNPredict/_learned_cut.py` reuses the same training hook, file and refusal, with its own rule for the cut.
- `research/width_learned/run.py`: 124's runner cut down. Modes `frozen` (hand-set numbers), `learn` (what training would have learned, worked out with
  the existing models) and `learned`. Test periods: f00-f14 (NNPredict f02-f14, as recorded), plus 2022 for NNNC and f15 for NNNC and NNPredict.
  Seeds 1 and 2 where a second model exists (NNNC, NNMT).
- Results are backtests at 0.1 % a side on a fixed wallet, as recorded. Binance.US raises its fees on 2027-01-15 (study 098), so they do not
  describe trading there after that date.
