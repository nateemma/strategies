# 053 order-book depth gate (w_free)

- **Pre-registration:** c3839f6a (`preregistration.json`). Code: `fetch.py`, `features.py`, `screen.py`, tests.
- **Data** (uncommitted): Binance UM bookDepth, 2023-01-01..2026-09-07, 10 alts + BTC.
  - 14,770 files checksum-verified, 6.1 GB, in `data/external/um_bookdepth/`;
  - 36 days are absent from the archive itself.

## Historical result (2023-26; no depth exists for 2022): no gate passes

| feature (gate cut) | AUC early / late | gate fires early / late | Δpp early / late | B25 ΔUSDT |
|---|---|---|---|---|
| D1 own depth vs 7 d median (< 0.5×) | 0.570 / 0.534 | 16.5% / 7.9% | −13.3 / −11.2 | −828 |
| D2 bid share of ±1% book (< 1/3) | 0.532 / 0.542 | 1.6% / 7.1% | −1.2 / −2.4 | −178 |
| D3 market median depth (< 0.7×) | **0.574 / 0.609** | 33% / 13.4% | −20.8 / −12.9 | −751 |
| D4 BTC depth (< 0.7×) | 0.585 / 0.503 | 25.6% / 15.9% | −17.2 / −0.1 | +86 |

- **The sign is reversed for all four.** AUC > 0.5 means the losers had the deeper books. A thin book at entry goes
  with WINNERS, which fits the book's liquidity-provision edge (Nagel 2012).
- **D3 is past the symmetric shuffle band in both eras on the reversed side.** With p05 ≈ 0.44–0.45, the mirror
  band is about 0.55–0.56, and D3 reads 0.574 / 0.609. This reversed direction was not pre-registered, so it is a
  non-blind lead only.

## Forward

- **Features:** `results/live_depth.feather`, built from the 036 binance.us record (top-20 notional).
- **Status:** 16 forward trades, 15 with depth, 2 losers → WAITING (the reading needs 30 losers).
- **Refresh:** re-run `features.py --forward-only`, then `screen.py --forward`, after a fresh w_free forward
  backtest.

## Amendment 1: reversed-sign D3 stake sizer (4bdcf049, `preregistration_amend1.json`, `sizer.py`)

- **Rule:** 2× stake when market depth D3 is thin.
  - Cut a: D3 < log 0.7, the original cut.
  - Cut b: rank-matched and causal. It fires when D3 is below the expanding 1% quantile of earlier bars. It exists
    because the binance.us top-20 book varies less, so cut a fired on 0 of the 15 forward trades. Only D3 values
    were inspected for that, never profits.
- **Historical result: HIST_SIZER_PASS on both cuts** (non-blind; offline; wallet ceiling not modelled).

| cut | fires early / late | Δpp early / late (shift p95) | excess vs capital-matched | top month | B25 ΔUSDT |
|---|---|---|---|---|---|
| a fixed | 33% / 13.4% | +20.8 (18.6) / +12.9 (6.6) | +6.7 / +10.9 | 14% / 28% | +751 |
| b rank-matched | 30% / 11.9% | +19.8 (17.4) / +11.5 (6.1) | +6.8 / +9.8 | 14% / 32% | +751 |

- **It overlaps the 046 burst sizer in 2023-24** (phi 0.51; 108 of 166 fires are burst trades).
  - On non-burst trades, the early excess is −0.9 pp, so in early the D3 sizer is mostly the burst sizer in disguise.
  - In late, phi is 0.18 and the non-burst excess is +3.9 pp, so it adds something beyond burst only there.
- **Forward (cut b):** 5 fires among 15 trades with depth; 2 losers → WAITING (30 needed). Fired trades' outcomes
  are not read before the reading.

## Part 3: historical execution cost (02a20360 `preregistration_cost.json`, `cost.py`)

- **Live costs:** book walks on 25 days of binance.us snapshots (10-16..11-09); fit on 18 days, holdout on 7.
- **Data:** UM archive extended to 2026-11-10 (`fetch.py --extend`; 693 files verified, 11-10 not yet published).
- **Deviation:** the walk grid adds stakes 1500 / 2500, so the sizer's doubled stakes interpolate inside the grid.
- **UM depth does not predict binance.us cost:** the β term was rejected by the pre-declared rule (β 2.47; holdout
  MAE at 900 USDT 1.545 vs 1.538 bps for β = 0). The cost is therefore time-invariant per pair and reflects how
  binance.us looked in Oct-Nov 2026.
- **Flagged** (holdout MAE > 5 bps): NEAR 12.0, DOT 7.0, AAVE 5.2.

| era | gross pp | cost pp | net pp | net, flagged pairs dropped | median round trip |
|---|---|---|---|---|---|
| E0 2022 | −14.9 | 5.7 | −20.6 | −9.6 | 15.1 bps |
| early | +42.8 | 3.9 | +38.9 | +32.0 | 12.3 bps |
| late | +14.6 | 2.3 | +12.3 | +13.3 | 5.6 bps |
| total | +42.5 (11.5 %/yr) | 11.9 | **+30.5 (8.3 %/yr)** | | |

- **Round trip by pair:** XRP 1.5, SOL 2.5, LINK 4.9, LTC 5.1, ZEC 5.3, AVAX 14.8, BCH 17.6, DOT 32.6, AAVE 34.9,
  NEAR 37.7 bps.
- **The D3 sizer survives the cost of its doubled stake.** Net excess vs capital-matched is +5.8 early and +10.6 late
  (extra cost 2.2 / 0.7 pp).
- **Caveat:** history is priced on today's binance.us book. US liquidity differed in 2022-24, so the costs for those
  years are an assumption, not a measurement.

## Part 3b: pair-agnostic OHLCV cost model (7418edc3 `preregistration_cost_ohlc.json`, `cost_ohlc.py`): NOT_VALIDATED

- **Validation:** fit on 9 pairs, predict the 10th, repeat for each pair. Error is per-side cost at 900 USDT.

| half-spread model | pooled error | pairs within 5 bps | AAVE / DOT / NEAR error |
|---|---|---|---|
| V (24 h volume), selected | 2.51 bps | 7 / 10 | 13.2 / 14.8 / 15.4 |
| CS+V | 2.59 | 7 | 13.3 / 14.8 / 15.4 |
| AR+V | 2.57 | 7 | 13.7 / 15.3 / 15.5 |
| CS | 3.01 | 7 | 12.8 / 16.8 / 14.8 |
| AR | 3.59 | 6 | 16.4 / 20.2 / 14.4 |

- **Why it fails:** the three wide-spread pairs (16-18 bps half-spread) aren't explained by volume or by the OHLC
  spread estimators. The model prices them at about 5 bps round trip against a measured ~35.
- **Time holdout:** 2.31 bps vs 1.57 for the flat per-pair model M0.
- **The restatement is not usable:** 10.75 %/yr net, median round trip 3.1 bps in 2022 rising to 4.8 in 2026. It
  under-prices the expensive pairs. Part 3 (M0, 8.3 %/yr) stays the cost reference.

### Part 3b amendment 1 (cf67c5b8): zero-return / flat-candle share: also NOT_VALIDATED

- **Result:** V+Z pooled error 2.81 bps with 7 of 10 pairs in tolerance (AAVE 12.0, DOT 15.7, NEAR 14.7); V+F 2.85
  with 7 of 10.
- **Why:** at the illiquid end, the candles carry no spread information.
  - DOT and AAVE do 3-7 k USDT a day, 80-95% of their candles are flat, and both AR and CS read 0.
  - AVAX and BCH are almost as quiet but quote 3.6 / 8.7 bps against 16-18.
  - NEAR has normal volume and candles but a 16 bps spread.
- **What it means for the next fixes:**
  - Trade counts (fix 2) could plausibly explain NEAR (few large prints?), but probably not DOT / AAVE, where there
    is almost nothing to count.
  - The anchored hybrid (fix 3) handles all three by construction; its untested part is the time scaling.

### Part 3b amendment 2 (6ec9d21d): binance.us trade counts: also NOT_VALIDATED

- **Data:** 035's raw klines plus a new 2026-09-01..11-11 extension (`fetch_us_ext.py`; 6,878 candles per pair).
- **Result:** N (24 h trade count) gives pooled error 2.61 bps with 7 of 10 pairs in tolerance (AAVE 9.5,
  DOT 13.6, NEAR 14.4); V+N and V+S 2.71. Trade count is the best single spread predictor so far
  (ln hs = 4.37 − 0.50 ln N), but DOT's and NEAR's spreads stay unexplained by anything public.

## Part 3c: anchored hybrid (b9093669 `preregistration_cost_hybrid.json`, `cost_hybrid.py`): EXTRAPOLATED

- **Model:** cost = the pair's measured live cost × clip((activity_t / activity at recording)^e, 0.25, 4).

| scaling | net pp E0 / early / late | net %/yr | median round trip 2022 → 2026 | clip rate | D3 sizer net excess early / late |
|---|---|---|---|---|---|
| trade count, e −0.50 (primary) | −17.9 / +40.6 / +12.0 | 9.4 | 6.1 → 13.9 bps | 27.5% | +6.2 / +10.8 |
| volume, e −0.39 | −17.6 / +40.2 / +12.4 | 9.5 | 4.5 → 8.0 | 20.1% | +6.2 / +10.7 |
| none (= M0) | −20.6 / +38.9 / +12.3 | 8.3 | 15.1 → 5.7 | 0 | +5.8 / +10.6 |

- **Within the 25 days the scaling hurts.** Holdout error at 900 USDT is 2.09 / 2.02 bps vs 1.54 for flat. Within a
  pair over weeks, activity doesn't track spread (ρ ≈ 0). The over-years scaling is therefore an untested
  assumption.
- **Clipping binds on 20-28% of trades,** mostly 2021-22, when activity was 10-50× higher.
- **ZEC behaves as predicted:** about 20 bps in 2022-24 (it was illiquid then) vs 13.8 in 2026.
- **The range is narrow:** 8.3-9.5 %/yr net across all three. The D3 sizer's net excess is +5.8..6.2 / +10.6..10.8
  in every variant.

## Live-source check: binance.us recording vs UM archive D3 (`live_agreement.py`, descriptive)
- **Overlap:** 2026-10-19 16:00 → 11-10 23:45 (2,111 bars). Nothing adopted.
- **Overall tracking is weak:** level corr 0.33 (rank 0.16, changes 0.21), best at lag 0. Per-pair D1 corr is ≈ 0
  except LTC 0.54.
- **The thin tail agrees far above chance**, but mostly through one event. At matched 1% / 5% rates, 10 / 49 bars
  are thin in both (day-shuffle null 0.2 / 5.7, p < 0.001). 41 of the 49 come from one episode on 10-29/30.
- **Episodes:** binance.us catches 3 of 5 archive thin episodes at 1% and 10 of 27 at 5% (within ±1 h). It sees the
  big market-wide thinning and misses most small ones. That is too few independent episodes to call it a proxy.
- **Option 1, ±1% band (11-14):** binance.us depth is recomputed within ±1% of mid, the archive's definition,
  instead of summing the top 20 levels. 26 of 28,020 snapshots have nothing within ±1% on one side and are dropped.

  | live definition | level / change / daily corr | 1% tail: episodes caught | 5% tail: episodes caught |
  |---|---|---|---|
  | top-20 levels (before) | 0.33 / 0.21 / 0.33 | 3 of 5 | 10 of 27 |
  | ±1% band, 10 pairs | 0.42 / 0.34 / 0.46 | 4 of 5 | 10 of 27 |
  | ±1% band, 5 pairs whose top 20 fully reaches ±1% | 0.25 / 0.10 / 0.29 | 3 of 8 | 6 of 25 |

  - The band definition helps modestly. Per-pair D1 is still ≈ 0 except LTC (0.55).
  - The like-for-like comparison on fully covered pairs is *worse*. So the remaining gap comes from the venue, not
    the measurement: binance.us pair books move independently of Binance futures, and only market-wide events are
    shared.
  - binance.us band-D3 swings more than the archive's (sd 0.13 vs 0.10; cut a fires 38 vs 21), so any live use
    needs the rank-matched cut b.

## Venue question: at what stake would a deeper venue beat binance.us? (`size_curve.py`, descriptive)
- **Method:** binance.us round-trip cost by stake size, from walking the recorded top-20 books (2026-10-16 → 11-14,
  10 pairs), weighted by w_free trade counts per pair. Where the 20 levels run out, the cost is a lower bound.

  | stake (USDT) | 150 | 300 | 1,000 | 2,500 | 5,000 | 10,000 | 25,000 |
  |---|---|---|---|---|---|---|---|
  | round trip (bps) | 15.5 | 16.1 | 18.2 | 21.7 | 26.9 | 87.7 | 404 |

- **Break-even** = the stake where the binance.us cost exceeds another venue's extra fee. It assumes that venue has
  zero spread and impact, the best case for it. Fees are lowest published tiers vs the backtest's 20 bps round trip.
  - Kraken maker (+30 bps): about 5,000-5,500.
  - Kraken taker (+60 bps): about 7,500-8,000.
  - Coinbase taker (+100 bps): about 10,500.
- **Pairs differ:** thin pairs (DOT, AAVE, AVAX) cross +30 bps at about 2,500-5,000. SOL and XRP never do, even at
  50,000.
- **Capacity:** at 10,000 the recorded book runs out in 72% of DOT and 56% of AVAX snapshots.
- **Conclusion:** at today's 150-300 stakes, binance.us is the cheaper venue, since the cost is almost all spread.
  A venue switch pays only at stakes of about 5,000-10,000 (wallets of about 80-170k at 6% per trade). At that
  size the binding issue is capacity, not fees.
