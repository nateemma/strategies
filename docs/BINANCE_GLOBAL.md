# Binance global: backtest comparison

> **Please read first.**
> - These are **backtest results**, not live or paper trading.
> - The author is in the US and **cannot trade Binance global**, so there will be no live results on it.
> - Past results do not predict future ones. Nothing here is advice to trade on any venue.
> - The models were trained on **Kraken** prices (Kraken-track books) or **binance.us** prices (binance.us-track books), not on Binance global's. Thresholds and width cuts are the books' own; only the market-state switches (crash flags, BTC 200-day bear days) are recomputed on Binance global prices.

**Tested through:** 2026-12-06 (end of f15). **Data through:** 2026-12-17. **Run:** 2026-12-26 (commit `50c3b7a3`). Seeds 1 and 2 (seed means shown), 1-minute detail on Binance global.

**Goals** (see the [research log](RESEARCH_LOG.md)): beat cash (3-month T-bill) by at least 3 points a year in each half; in the 2022 stress year lose no more than 15 % with a drawdown of at most 25 %.

## Kraken track

The Kraken books on Binance global and on Kraken. HE2 + S25 holds crash entries through the crash, enters with maker orders, and trades quarter stakes while BTC is below its 200-day average. The next rows add, one after the other, maker exits (study 086), stakes of 0.5 to 1.5 times normal by the entry's volatility (096), and 0 to 2 times instead (104). These steps were chosen on Kraken over the same periods, so this is not a blind test of them; the two volatility versions are provisional until new data confirms them.

| Book | Venue | Early %/yr (2023-24) | Late %/yr (2025-26) | Excess over cash, early / late (pts) | 2022 / drawdown | 2022 risk goals met | f15 (90 days) | Trades early / late / 2022 / f15 |
|---|---|---|---|---|---|---|---|---|
| g03 (Kraken baseline) | Binance global | +31.1 | +14.5 | +26.0 / +10.6 | -14.5 % / 31.4 % | no | -2.5 % | 563 / 730 / 746 / 117 |
| g03 (Kraken baseline) | Kraken | +11.3 | -1.6 | +6.2 / -5.5 | -46.9 % / 53.2 % | no | -5.6 % | 566 / 727 / 678 / 120 |
| HE2 + S25 | Binance global | +32.6 | +12.1 | +27.6 / +8.2 | -7.4 % / 10.2 % | yes | +1.1 % | 546 / 699 / 720 / 114 |
| HE2 + S25 | Kraken | +13.5 | +3.4 | +8.5 / -0.5 | -13.5 % / 14.1 % | yes | -0.9 % | 532 / 687 / 600 / 114 |
| HE2 + S25 + maker exits (Kraken candidate) | Binance global | +31.7 | +7.3 | +26.6 / +3.4 | -8.8 % / 11.1 % | yes | +1.2 % | 549 / 690 / 716 / 113 |
| HE2 + S25 + maker exits (Kraken candidate) | Kraken | +16.0 | +3.6 | +11.0 / -0.3 | -13.8 % / 14.4 % | yes | -0.2 % | 530 / 684 / 597 / 113 |
| + volatility sizing (provisional) | Binance global | +38.1 | +15.7 | +33.1 / +11.8 | -6.4 % / 10.1 % | yes | +1.1 % | 542 / 682 / 716 / 113 |
| + volatility sizing (provisional) | Kraken | +20.9 | +7.5 | +15.8 / +3.6 | -12.9 % / 13.4 % | yes | +0.1 % | 527 / 673 / 598 / 113 |
| + stronger volatility sizing (provisional) | Binance global | +43.9 | +23.7 | +38.9 / +19.8 | -4.0 % / 10.2 % | yes | +1.1 % | 533 / 674 / 713 / 113 |
| + stronger volatility sizing (provisional) | Kraken | +25.1 | +11.2 | +20.1 / +7.3 | -11.4 % / 12.2 % | yes | +0.1 % | 525 / 663 / 594 / 113 |

Reading the newer rows (figures of 2026-12-26):

- **Maker exits do not help on Binance global.** They exist to save Kraken's higher taker fee; here they save only the spread and give up some of the bounce. Late half: 12.1 without, 7.3 with, mostly from the October 2025 crash fold.
- **The late half depends on that one crash fold** (fold f11, 17 September to 16 December 2025). Without it, the late half is 4.1 (HE2 + S25), 2.8 (maker exits), 6.2 (volatility sizing) and 8.5 %/yr (stronger sizing).
- **Volatility sizing was not run without maker exits**, so that combination is untested here.

## binance.us track

The two binance.us books on Binance global and on binance.us (their recorded runs: 15-minute detail, the backtest's 0.10 % per side, no spread, so before live US costs). These books were not run on Kraken for this comparison (cs_aro on Kraken is study 073's g02; see the research log). all3k has no recorded 2022 run on binance.us.

| Book | Venue | Early %/yr (2023-24) | Late %/yr (2025-26) | Excess over cash, early / late (pts) | 2022 / drawdown | 2022 risk goals met | f15 (90 days) | Trades early / late / 2022 / f15 |
|---|---|---|---|---|---|---|---|---|
| cs_aro (binance.us reference) | Binance global | +31.6 | +11.9 | +26.6 / +8.0 | -31.4 % / 48.9 % | no | +0.2 % | 560 / 724 / 1091 / 117 |
| cs_aro (binance.us reference) | binance.us (recorded, 15m, before live US costs) | +20.2 | +10.9 | +15.1 / +7.0 | -11.7 % / 26.4 % | no | +2.3 % | 411 / 519 / 880 / 88 |
| all3k (top binance.us book) | Binance global | +55.2 | +13.5 | +50.2 / +9.6 | -55.3 % / 80.5 % | no | +3.0 % | 402 / 546 / 623 / 92 |
| all3k (top binance.us book) | binance.us (recorded, 15m, before live US costs) | +39.9 | +20.4 | +34.9 / +16.6 | n/a (not run) | n/a | +10.0 % | 396 / 512 / n/a / 85 |

## How much is cost? (Kraken track)

The same trades priced at each venue's costs. **Price part** = Kraken's trades vs Binance global's trades, both at Binance global costs (different prices, fills and stops). **Cost part** = Kraken's trades at Kraken costs vs at Binance global costs. They add up to the gap (Kraken minus Binance global).

| Book | Period | Kraken | Binance global | Gap | Price part | Cost part |
|---|---|---|---|---|---|---|
| g03 (Kraken baseline) | early %/yr | +11.3 | +31.1 | -19.8 | -3.7 | -16.0 |
| g03 (Kraken baseline) | f15 % | -5.6 | -2.5 | -3.1 | +1.7 | -4.9 |
| g03 (Kraken baseline) | late %/yr | -1.6 | +14.5 | -16.2 | +0.3 | -16.5 |
| g03 (Kraken baseline) | 2022 % | -46.9 | -14.5 | -32.4 | -4.4 | -28.0 |
| HE2 + S25 | early %/yr | +13.5 | +32.6 | -19.1 | -8.4 | -10.7 |
| HE2 + S25 | f15 % | -0.9 | +1.1 | -2.0 | +0.3 | -2.3 |
| HE2 + S25 | late %/yr | +3.4 | +12.1 | -8.7 | +0.2 | -8.9 |
| HE2 + S25 | 2022 % | -13.5 | -7.4 | -6.1 | +1.4 | -7.5 |
| HE2 + S25 + maker exits (Kraken candidate) | early %/yr | +16.0 | +31.7 | -15.7 | -8.4 | -7.3 |
| HE2 + S25 + maker exits (Kraken candidate) | f15 % | -0.2 | +1.2 | -1.4 | +0.2 | -1.6 |
| HE2 + S25 + maker exits (Kraken candidate) | late %/yr | +3.6 | +7.3 | -3.6 | +2.3 | -6.0 |
| HE2 + S25 + maker exits (Kraken candidate) | 2022 % | -13.8 | -8.8 | -5.0 | +0.4 | -5.3 |
| + volatility sizing (provisional) | early %/yr | +20.9 | +38.1 | -17.3 | -9.4 | -7.9 |
| + volatility sizing (provisional) | f15 % | +0.1 | +1.1 | -1.0 | +0.0 | -1.1 |
| + volatility sizing (provisional) | late %/yr | +7.5 | +15.7 | -8.2 | -2.3 | -5.9 |
| + volatility sizing (provisional) | 2022 % | -12.9 | -6.4 | -6.4 | -0.4 | -6.0 |
| + stronger volatility sizing (provisional) | early %/yr | +25.1 | +43.9 | -18.8 | -10.9 | -7.9 |
| + stronger volatility sizing (provisional) | f15 % | +0.1 | +1.1 | -1.0 | +0.0 | -1.0 |
| + stronger volatility sizing (provisional) | late %/yr | +11.2 | +23.7 | -12.5 | -6.7 | -5.8 |
| + stronger volatility sizing (provisional) | 2022 % | -11.4 | -4.0 | -7.5 | -1.0 | -6.5 |

## Costs on Binance global

| Book | Gross early / late %/yr (before costs) | Net base fees | With BNB fee discount | With 3 bp spread |
|---|---|---|---|---|
| g03 (Kraken baseline) | +36.6 / +22.4 | +31.1 / +14.5 | +32.3 / +16.3 | +30.0 / +13.1 |
| HE2 + S25 | +37.5 / +17.0 | +32.6 / +12.1 | +33.8 / +13.2 | +32.1 / +11.6 |
| HE2 + S25 + maker exits (Kraken candidate) | +36.4 / +12.0 | +31.7 / +7.3 | +32.8 / +8.4 | +31.6 / +7.1 |
| + volatility sizing (provisional) | +43.1 / +20.3 | +38.1 / +15.7 | +39.4 / +16.8 | +38.0 / +15.6 |
| + stronger volatility sizing (provisional) | +49.0 / +28.1 | +43.9 / +23.7 | +45.2 / +24.8 | +43.8 / +23.6 |
| cs_aro (binance.us reference) | +37.0 / +19.9 | +31.6 / +11.9 | +32.8 / +13.7 | +30.6 / +10.5 |
| all3k (top binance.us book) | +67.5 / +32.4 | +55.2 / +13.5 | +58.0 / +17.8 | +53.0 / +10.1 |

## Method and data

- **Prices:** Binance's public historical data archive (spot klines, 15-minute and 1-minute), 2112 files, each checked against the checksum Binance publishes; list in `research/venue_global/manifest.json`. Missing intervals are filled at the previous close with zero volume.
- **Costs:** Binance spot fees as published on 2026-12-19: base tier 0.10 % maker and taker (0.075 % with the BNB discount, shown above); 1 basis point spread on taker trades (3 bp shown above); maker entries that fill inside their 15-minute bar and maker exits that fill pay no spread. Kraken: its fee tiers by the book's 30-day volume plus 2 bp. binance.us: as recorded.
- **Returns:** a fixed 10,000 USD wallet; %/yr in the halves, totals for 2022 (four quarters, each on a fresh wallet; drawdown chained on one wallet) and f15 (2026-09-07 to 2026-12-06). Excess over cash uses the 3-month T-bill rate of the same days.
- **Liquidity:** the books keep their volume limits. Binance global trades far more than binance.us, so those limits rarely bind; all3k (stake up to 3,000 USD when the candle allows) trades near full size more often there.
- **Market-state switches on Binance prices:** 3880 crash-flagged bars (overlap with Kraken's flags 87%); BTC below its 200-day average on y2022 100%, early 20%, late 53%, f15 26% of days.
- **Checks before any result was read:** every run's log shows the Binance global config, data directory and the source book's own model (same model key; no retraining); every fold traded; most matched trades opened at a different price than on the source venue (so the Binance prices were really used); HE2 + S25 held every crash entry and logged its quarter stakes; every maker exit is accounted for in the exit log; every volatility multiplier was recomputed from the Binance global bars. One check was fixed during the first run: two books load their models through a link to an older folder, and the log check now accepts the linked path (same file).
- **Volatility sizing:** the multiplier ranks an entry's volatility on Binance global against the volatility of the book's earlier entries on **Kraken** (the frozen lists of studies 096 and 104). They were not rebuilt on Binance global.
- **Re-run:** `zsh research/venue_global/run_global.sh` (downloads new archive files, verifies, re-runs, rewrites this page).

### Data coverage

| Pair | First bar | Last bar | Filled 15m bars | 1m rebuilds 15m |
|---|---|---|---|---|
| ZEC | 2021-01-01 | 2026-12-17 | 0.03% | 99.82% |
| XRP | 2021-01-01 | 2026-12-17 | 0.03% | 99.99% |
| SOL | 2021-01-01 | 2026-12-17 | 0.03% | 99.98% |
| LINK | 2021-01-01 | 2026-12-17 | 0.03% | 99.91% |
| NEAR | 2021-01-01 | 2026-12-17 | 0.03% | 99.98% |
| AAVE | 2021-01-01 | 2026-12-17 | 0.03% | 99.88% |
| AVAX | 2021-01-01 | 2026-12-17 | 0.03% | 99.97% |
| LTC | 2021-01-01 | 2026-12-17 | 0.03% | 99.90% |
| BCH | 2021-01-01 | 2026-12-17 | 0.03% | 99.80% |
| DOT | 2021-01-01 | 2026-12-17 | 0.03% | 99.90% |
| BTC | 2021-01-01 | 2026-12-17 | 0.03% | 99.99% |
| ETH | 2021-01-01 | 2026-12-17 | 0.03% | 99.99% |

Per-seed figures: `research/venue_global/out/results.json`. Earlier versions of this page: its git history.
