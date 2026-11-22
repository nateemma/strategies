# 073 Research (Phase 0)

## R1 Kraken fee schedule
- **Decision**: use Kraken Pro's published spot schedule (retrieved 2026-11-22, kraken.com/pro/fees), taker / maker by
  30-day USD volume: $0+ 0.80/0.40, $2.5K+ 0.60/0.30, $10K+ 0.38/0.22, $25K+ 0.35/0.20, $50K+ 0.30/0.15, $100K+ 0.25/0.12,
  $250K+ 0.22/0.10, $500K+ 0.20/0.08, $1M+ 0.18/0.06. Stored as `research/venue_kraken/fees_20261122.json`.
- **Rationale**: 072/073 used 0.40% as "base" and 0.26% as "tier" from memory; the real base (< $2.5K) is 0.80% and the
  0.40% column corresponds to roughly the $10-25K tier. Each book is read at the tier its own trailing-30-day traded
  notional reaches (computed per month from its trades), with a cold-start month at the tier of the first month.
- **Alternatives**: fixed-fee columns only (kept as sensitivities, not the reading).

## R2 Forward extension past 2026-09-30
- **Decision**: Kraken public trade history (ccxt `fetch_trades`, paginated by `since`) aggregated to 15m OHLCV for
  2026-09-01 onward; accepted only if it reproduces the archive on the 2026-09 overlap (OHLC within 1 tick, volume within
  1%, >= 99% of bars). Quarterly archive files replace it when published (2026Q4 at quarter end).
- **Rationale**: no account needed; ~3 months x 10-40 pairs is hours of network time, CPU-light.
- **Alternatives**: wait for quarterly files only (forward reads blocked until 2027-01).

## R3 Maker (post-only) entries in backtests
- **Decision**: a default-off, strategy-agnostic `MakerEntryMixin` (utils/) setting `custom_entry_price` = signal-bar close
  x (1 - k bp); freqtrade backtesting fills a limit when low <= rate <= high within the 10-min unfilled timeout, i.e. on
  the entry candle only. Two fill rules: TOUCH (freqtrade's) and THROUGH (counted filled only if low <= rate x (1 - 1 bp);
  applied offline by re-checking each filled entry against its candle). Missed fills are missed trades. k in {0, 5, 10} bp.
- **Rationale**: freqtrade has no queue model; TOUCH is optimistic, THROUGH conservative; the truth lies between.
- **Alternatives**: depth-based fill simulation (needs >= weeks of Kraken depth; Phase C).

## R4 Frozen-model operating-point re-tune (Story 4a)
- **Decision**: cs_aro family only first (most promising in Story 2). Parameter spaces, one at a time on early folds:
  (a) prediction-threshold agree share {0.5 (current), 0.4, 0.3, 0.2} re-picked per fold by the existing control-sizer
  picker on each fold's own training window (no test data); (b) then ATR take-profit band (current C2 2.897xATR,
  [1%,5%]) floor {1%, 1.5%, 2%}; (c) then maker k. Selection = best early net at the R1 tier for the $10k wallet; late
  is the confirmation (both halves > 0 and > control at its own fee).
- **Rationale**: Story 2 shows late gross/trade 25-47 bp vs ~70 bp round trip at the realistic tier; fewer, higher-
  conviction trades and a higher TP floor attack exactly that; constitution VIII (one space at a time).

## R5 Local history store for the live bot (Story 7a)
- **Decision**: `utils/HistoryStore` + updater: 15m feathers per pair seeded from the archive + R2 trades, appended each
  boundary from Kraken's OHLC endpoint (last 720 bars, overlap-checked). Integration into the bot's startup is a Phase C
  task (strategy-side merge in the populate step, default off).
- **Rationale**: Kraken OHLC returns only 720 bars; NNNC needs ~920 at startup (reference_live_history_buffer).

## R6 Model identity for Kraken-native models and the dry-run
- **Decision**: native models are trained under the Kraken plan's own fold classes on the `_USDT`-named Kraken feathers
  (whitelist unchanged -> key would collide with binance.us weights), so they MUST live under distinct storage
  (class prefix `*_KN` -> saved_data/<class>_fNN) and declare a distinguishing key attribute (`DATA_VENUE = "kraken"` in
  MODEL_KEY_ATTRIBUTES of the _KN classes only). The dry-run bot needs /USD names: a mainline model (MAINLINE_FREE ignores
  the whitelist) trained on Kraken data in Phase B.
- **Rationale**: FR-008 (never overwrite binance.us models).

## R7 Venue-specific findings without retraining (Story 5)
- **Decision**: (a) stale-print audit (zero-volume share, close->next-open jump distribution, Kraken vs binance.us per
  pair); (b) cross-venue gap: compute the 063 gap IC with Kraken in place of binance.us on EXISTING local global-venue
  candles only (no new download; never Binance global API); (c) rvol guard pass rate on Kraken vs binance.us; (d) liquidity
  cap binding share; (e) pair universe: 070 stage 1 on Kraken volume for the Kraken-listed subset of the 199 candidates
  (archive members range-read, R1 of 072).
- **Rationale**: all CPU and offline.

## R8 $50k wallet twins
- **Decision**: config copies with dry_run_wallet and stake_amount x5 (Kraken twins + binance.us twins), CPU backtests,
  frozen models. Fees at each book's own tier.
