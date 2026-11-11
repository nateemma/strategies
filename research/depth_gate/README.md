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
