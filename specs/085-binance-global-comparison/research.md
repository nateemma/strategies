# Research: Binance Global Venue Comparison (085)

## 1. Data source and verification

- **Decision**: Binance's public archive (`data.binance.vision`), spot klines:
  - monthly files: `spot/monthly/klines/<SYM>USDT/<tf>/<SYM>USDT-<tf>-YYYY-MM.zip`;
  - daily files for the current, unfinished month: `spot/daily/klines/...`.

  Each zip is verified against its published `<file>.zip.CHECKSUM` (SHA-256) before use. The result is recorded in `research/venue_global/manifest.json` (url, checksum, bytes, fetched_at, status).
- **Rationale**: the archive is static and not geo-blocked; the live API returns 451 from the US. The checksums are published per file. Study 035 used it for the 15m data already on disk.
- **Checked 2026-12-19**:
  - `NEARUSDT-1m-2024-01.zip.CHECKSUM` returns a SHA-256 line;
  - the monthly 1m file for 2026-11 and the daily file for 2026-12-05 both exist (HTTP 200);
  - a monthly 1m file is about 1.6 MB.
- **Alternatives**: the live REST API, rejected (blocked from the US, no history guarantee); third-party aggregators, rejected (licensing, not verifiable).

## 2. Timestamp units

- **Decision**: detect the unit per row. Open times above 10^14 are microseconds; anything else is milliseconds.
- **Rationale**: Binance switched its spot archive to microseconds from 2025-01-01. Both the new 1m file (`NEARUSDT-1m-2025-06`: `1748736000000000`) and the 15m files already on disk (`NEARUSDT-15m-2025-06`) show it. Treating them as milliseconds would push dates into the far future.
- **Alternatives**: switch by file date, rejected (fragile if Binance back-fills).

## 3. Candle files and gaps

- **Decision**: write `<SYM>_USDT-15m.feather` and `<SYM>_USDT-1m.feather` (date, open, high, low, close, volume) into `user_data/data/binance_global_priced`. Missing intervals are filled at the previous close with zero volume, as `kraken_priced` and `kraken_f15` do. Acceptance:
  - every source file checksum-verified;
  - bars continuous;
  - the 1m bars rebuild the 15m bars from traded minutes only on ≥ 99 % of bars (the lesson from 082 amendment 5);
  - the converted 15m equals the 035 copy on every common bar.
- **Rationale**: the same conventions as the Kraken datadirs, so freqtrade and the readers need no change.

## 4. Costs

- **Decision**:
  - **Fees**: base tier 0.10 % maker and taker, which equals the backtest's own 0.10 %/side, so the fee adjustment is zero. The BNB-discount sensitivity is 0.075 % on both legs.
  - **Spread**: 1 bp per taker leg; 3 bp as sensitivity. Maker entries pay no spread.
  - **Net per trade**: `profit_abs − stake × (fee_in + fee_out − 2 × 0.10 %) − stake × spread × taker_legs`.
- **Rationale**: the user accepted these on 2026-12-19. A 10k wallet stays in the base tier.
- **Alternatives**: VIP tiers, not relevant at this size.

## 5. Models, thresholds, width cuts, switches

- **Decision**: no retraining. Each book uses its existing models, thresholds and width cuts:
  - Kraken track: Kraken-trained g03 models for f00–f14, the 2022-check models, and f15's models.
  - binance.us track: cs_aro's f00–f14 models, `y22cs_aro` for 2022, `f15_cs_aro` for f15; all3k shares cs_aro's models.

  The market-state switches are recomputed on Binance global prices with the existing rules: 079's A1 crash flags on Binance closes, and the 200-day BEAR days on Binance BTC/USDT. They are passed through the existing `FT_CRASH_FLAGS` / `FT_BEAR_BTC` overrides.
- **Rationale**: thresholds and width cuts are model-calibration parameters. Keeping them is the same price-transfer test 072 used for Kraken ("does the book transfer"). The switches describe the market the book trades in, so they use that market's prices.
- **Spec note**: the spec's assumption "thresholds, width cuts and switches computed from each run's own venue prices" is refined here: switches are recomputed, thresholds and width cuts are kept. The spec is updated to match.
- **Alternatives**: re-picking thresholds on Binance prices. Rejected for this feature: it mixes calibration with the venue effect, and it can be added later.

## 6. Liquidity

- **Decision**: keep the books' existing volume rules (`confirm_trade_entry` headroom, all3k's fillable cap).
- **Rationale**: Binance global volume on these pairs is many times binance.us's, so these rules rarely bind. all3k will trade near its full 3,000 stake more often than on binance.us. That is a real venue effect and is reported, not removed.

## 7. Other-venue figures and the cost swap

- **Decision**:
  - **Kraken track**: the Kraken figures come from the recorded 1-minute runs (`g03_1m`, `S25` (opt3), `y22m`, `f15m`).
  - **Cost swap**, both directions:
    - Binance global trades re-priced with `opt1.net` (Kraken tiers by the book's volume, maker on in-bar maker fills, taker + 2 bp);
    - Kraken trades re-priced with the Binance global cost function.

    Gap decomposition: total = (Kraken prices, Kraken costs) − (global prices, global costs) = price part (both at global costs) + cost part (Kraken trades, Kraken vs global costs).
  - **binance.us track**: the binance.us figures come from the recorded runs (15m, backtest 0.10 %/side, no spread). The report states that this is a different simulation level, and that live US costs are not applied ("before live US costs", as recorded).
- **Rationale**: FR-006 and FR-008. Re-pricing identical trades isolates the cost exactly.

## 8. Cash floor

- **Decision**: `research.cash_hurdle.cash.add_floor` per half, and `cash_pct` for 2022 and f15. The rates come from FRED DTB3 on disk, fetched 2026-12-16 and covering to 2026-12-14.

## 9. Report

- **Decision**: `docs/BINANCE_GLOBAL.md`, generated, plain markdown tables, linked from `README.md` with one line.
  - **First screen**: a caveats box, data end date and run date.
  - **Then**: one table per track (book × venue: early / late %/yr, 2022 / drawdown, f15, excess over cash, cost share), the cost swap table, sensitivity, method and data notes.
  - **Colours**: none needed (plain tables).
- **Rationale**: GitHub renders markdown natively. The user asked for a page viewable on GitHub.
