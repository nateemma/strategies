# Kraken: work needed before a live (or dry-run) strategy test

Written 2026-11-27. Order is roughly the order to do it in.

**Status 2026-12-19** (model: g03 = NNNC_CS_ARO_KN_G03, KEPT_STRONG on two seeds + placebos):
- 1 done (all agree).
- 2 not started: only needed if a tree score is used (the g03 + tree combined sizer is being tested, preregistration_g03_tree.json).
- 3 partly: the dry-run bot produced predictions on all 719 startup candles; the per-input look-back audit is not written down.
- 4 done for g03 (B4 mainline, trained to 2026-09-07; agree threshold 0.7573, width cut = f14's); no retraining cadence yet.
- 5 done for the dry-run (config/config_kraken_dryrun.json, port 8082); real wallet size still open.
- 6 running since 2026-12-07 (scripts/kraken_dryrun.sh). **First trade-by-trade comparison 2026-12-19** (research/kraken_dryrun/compare.py, out/compare_1m.json): all 6 bot trades (8-19 Dec) are the backtest's, same bar, tag and stake, none extra either way, none since the 16 Dec cut change in either; at 1-minute detail all exit reasons agree (exits within 0.3-5 min), total -92.8 bot vs -87.2 backtest, the gap = entry slippage (bot buys at the ask ~15 s after the open, mean ~8 bp). A 15-minute backtest misses one intra-bar take-profit, so compare at 1-minute detail. Small sample: re-run as trades accumulate.
- 7 not started (user's decision).

## 1. Live candles = backtest candles
- `research/venue_kraken/live_candles.py` compares Kraken's OHLC endpoint (what freqtrade reads live) with our
  trade-built forward bars on their overlap. Result in `live_candles.json`.
- 2026-11-27 result: ALL AGREE, 12 pairs, 282-718 bars each, OHLC and volume identical on 100% of compared bars. One AAVE
  interval was empty (live gives a zero-volume bar; trade-built bars have no row): fill empty intervals the same way
  in both before relying on bar-count features. Re-run after the daily fetch for a longer overlap if wanted.

## 2. Model inputs computed live, not read from files
- The tree veto and the tree/HGB sizers read **precomputed per-fold parquet scores** (`user_data/data/kraken_tree`,
  `hgb_sizer`). Live there is no such file.
- `tree.py fit` saves scores only, **not the fitted tree**. Needed: save the model (joblib) per fit, load it in the
  strategy, compute ARO's 24 inputs on the live frame, score the last bar.
- Parity test: on a backtest window, the in-strategy score == the parquet score on every bar (to 1e-9).
- Same for any future offline score (stacking combiner, calibrated sizer).

## 3. Warm-up fits the live history
- Kraken's OHLC endpoint returns **720 × 15m candles (~7.5 days)**; binance.us live gives ~920.
- Audit every input's look-back (ARO's inputs, atr_pct_roll, guard metric, bb_width, the model window,
  `startup_candle_count`) against 720. Anything longer needs a local history store seeded from the files and
  appended live (the approach chosen in 040), or must be dropped.

## 4. A model for the live period
- Walk-forward folds stop at 2026-09-07. Live needs ARO (and the tree) trained through a recent date with the
  same recipe, plus the per-period rules re-applied: ARO agree threshold (pick rule), veto cut (isotonic on all
  prior trades), and a retraining cadence (every 90 days = the fold length).
- ARO training is GPU work: one trainer at a time, after the queue.

## 5. Config
- Kraken exchange config with USD pairs; taker orders (what the backtests assume); Kraken minimum order sizes.
- Wallet: the funded-wallet result says cs_aro needs > ~$12k (peak 12k) and all3k ~ $40k (peak 40k) not to bind.
  A smaller real wallet changes which trades are taken (wallet_bind) and needs its own backtest first.
- Fees: the verdicts use Kraken taker fees with monthly volume tiers; a new account starts at the lowest tier.

## 6. Dry-run before live
- A separate dry-run bot (own port; never touch the binance.us bots or the depth recorders) with the execution
  recorder, as `scripts/live_nnnc.sh` does for binance.us.
- After a few weeks: replay the same window in a backtest and compare trade by trade (entries, stakes, exits).
- Restart procedure added to the reboot notes; nothing auto-restarts except cron.

## 7. Live
- API keys and the decision to trade real money are the user's.
