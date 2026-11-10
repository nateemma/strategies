# Research decisions: 048

**R1 Freezing via the fold pin.**
- **Decision:** the forward plan copies the b150w plan's f14 fold entry, with these changes: fold_id `fwd1`,
  test_timerange `20260907-20261110`, test_start/end, strategy_class `<base>_fwd1`, arm_tag `fwd_<arm>_b150w_fwd1`.
  train_timerange stays f14's `20210101-20260614`, so the generated class pins MODEL_TRAIN_TIMERANGE to it.
  The model key, WIDTH_CUTS[key] and BURST_SHARES[key] then resolve to f14's. `model_source` is set, so
  run_folds refuses to train.
- **Check:** build asserts that fold_has_model is true and that the key equals the f14 class's.
- **Alternative:** retrain to 09-07. Rejected: not what would trade today, and it adds a new model.

**R2 Config.** `config_wf_b150w.json` (base 150, wallet 2500), as for 046's PASS.

**R3 Independent burst flag.**
- **Formula:** `sd = close.rolling(5).std(); asd = sd.rolling(10).mean(); v = sd / asd (asd 0 → 1);
  t = clip(14 / round(v) (0 → 1), 5, 30), NaN → 14`. Burst = t < 14 on the signal bar (open − 15 min), computed
  per pair on the raw 15m file from 2026-06-01.
- **Validation:** a test compares it with the 037 cache's `base:dymi_period` over 2026-06-01 → 09-06, and
  requires ≥ 99.9% agreement on the flag before the forward run.

**R4 Reading.**
- **Rule:** the paired difference is Σ profit_abs (sizer) − Σ profit_abs (width) over matched trades. The
  bootstrap draws 10,000 resamples of matched trades (seed 48); the 90% interval is the 5th to 95th percentile.
- **Outcomes:**
  - CONSISTENT: total pp difference sizer − width > 0, AND placebo − width < sizer − width.
  - INCONSISTENT: the difference is < 0 and the interval's upper bound is < 0.
  - INCONCLUSIVE: anything else, or fewer than 5 burst trades.
- **Totals:** pp are the backtest's total return on the 2500 wallet.

**R5 Instrument.**
- (i) the neutral arm's trades_hash and profit_abs sum equal the width book's;
- (ii) on matched trades, pooled mean realised multiplier burst > calm;
- (iii) R3's flag equals the tag on ≥ 99%;
- (iv) entries match ≥ 98% for both the sizer and the placebo;
- (v) the 2026-11-10 data audit is recorded (no gap > 1 h in the window on any traded pair; 0 changed candles
  against the cache) and re-computed by instrument.py.

**R6 Mechanism table (descriptive).** On the width book's forward trades: burst vs calm n, mean profit_ratio
(bp) with a 90% bootstrap interval (same seed), and the difference. Repeated at 15 bp per side (profit_ratio −
0.003).
