# Data Model: Binance Global Venue Comparison (085)

## Manifest entry (`research/venue_global/manifest.json`, keyed by archive path)
| Field | Rule |
|---|---|
| url | `https://data.binance.vision/data/spot/{monthly|daily}/klines/<SYM>USDT/<tf>/<file>.zip` |
| sha256 | Equals the published `.CHECKSUM`; otherwise status = `mismatch` and the run stops |
| bytes, fetched_at | Recorded at download |
| status | `verified` \| `mismatch` \| `missing` (404 for a month before the listing) |

## Candle set (`user_data/data/binance_global_priced/<SYM>_USDT-{15m,1m}.feather`)
- Columns: date (UTC), open, high, low, close, volume (base units).
- Symbols: ZEC XRP SOL LINK NEAR AAVE AVAX LTC BCH DOT (traded) plus BTC and ETH (inputs and switches).
- Validation:
  - bars continuous;
  - filled bars (zero volume, at the previous close) counted per pair;
  - the 1m bars rebuild the 15m bars (traded minutes only) on ≥ 99 %;
  - the 15m bars equal study 035's copies on common bars.
- Summary: `research/venue_global/out/data.json` (per pair: first, last, bars, filled share, rebuild match, accepted).

## Venue cost schedule
| Venue | Maker | Taker | Spread (taker legs) | Source |
|---|---|---|---|---|
| Binance global | 0.10 % (BNB 0.075 %) | 0.10 % (BNB 0.075 %) | 1 bp (3 bp sensitivity) | Binance spot fee page, dated in the report |
| Kraken | tier by 30-day volume | tier by 30-day volume | 2 bp | `research.venue_kraken.tiers` (as recorded) |
| binance.us | as recorded | as recorded | none | recorded results, "before live US costs" |

## Book
| Book | Track | Class base | Models | Execution |
|---|---|---|---|---|
| g03 | Kraken | NNNC_CS_ARO_KN_G03 (+_Y22, _F15) | Kraken-trained | taker |
| HE2 + S25 | Kraken | g03 + BearSize(sma200, 0.25) + CrashHold + Maker(E2) | as g03 | maker entries, taker fallback |
| cs_aro | binance.us | NNNC_CS_ARO (+_Y22, _F15) | binance.us-trained | taker |
| all3k | binance.us | NNNC_CS_ARO_ALL3K (+ y22 / f15 equivalents) | cs_aro's | taker, stake to the fillable cap |

## Run
- Key: (book, period ∈ {wf f00–f14, y2022 f00–f03 quarters, f15}, seed ∈ {1, 2}).
- Run id: `gl_<book>_<period>_<seed>`.
- Plan derived from the book's existing plan for that period and seed. The config (datadir → binance_global_priced, 1m detail), the run id and tags change, and so does the strategy class: a generated `<source class>_GL` subclass (no attribute changes), so that hold and bear-size logs never overwrite the source studies' logs. The model key must equal the source plan's.
- Outputs: freqtrade results (in `evaluation/folds/`, committed as for other runs) and trades read by `research.kraken_maker.m1.trades`.

## Result (`research/venue_global/out/results.json`)
For each book and seed: trades per period, early and late %/yr, 2022 sum and chained drawdown, f15 total, gross (at 0.10 %/side, no spread), net at base, BNB and 3 bp, cost share, cash excess per half, and RISK met.

The cost swap applies to the Kraken track: global trades at Kraken costs, and Kraken trades at global costs.

## Report (`docs/BINANCE_GLOBAL.md`)
Generated from `results.json`, the recorded venue results, the data summary and the run metadata (data end, run date, commit). Its layout is in [contracts/report.md](contracts/report.md).
