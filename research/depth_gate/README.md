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
