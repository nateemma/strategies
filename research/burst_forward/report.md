# 048 blind forward check of the 046 burst sizer — report

Window 20260907-20261110 (UTC; last candle 2026-11-10 15:00 is after the end), fold f14 frozen, base 150 / wallet 2500. Rule: `preregistration.json` (commit `ed1411b3`), committed before any forward arm ran.

**Power first**: in-sample 0.73 trades/day -> ~47 trades (~13 burst); per-trade paired diff mean +0.30, sd 2.56 USDT -> forward SE ~0.38; P(diff > 0 | true effect at in-sample size) ~0.79 vs 0.50 under none. A sign check that is blind, not a confirmation: CONSISTENT is weak support, INCONSISTENT a warning; neither promotes nor kills.

## Reading: **INCONCLUSIVE**

- pp: width +4.57, sizer +4.31, placebo +4.79 (trades 48 / 48 / 48)
- sizer − width -0.26 pp; paired -6.60 USDT, 90% CI [-18.0272, 5.29]; placebo − width +0.22 pp
- burst trades 12 (share 0.25); realised multiplier burst 1.5317 / calm 0.7912; capital ratio 0.9767; blocked share 0.0; force-closed at end 0

## Mechanism (width book's forward trades, mean profit ratio, bp)

| costs | burst n | burst bp (90% CI) | calm n | calm bp (90% CI) | diff (90% CI) |
|---|---|---|---|---|---|
| 5bp | 12 | 139.6 [68.3443, 202.6289] | 36 | 165.6 [102.3741, 219.7295] | -25.9 [-116.5, 62.8] |
| 15bp | 12 | 109.6 [38.3443, 172.6289] | 36 | 135.6 [72.3741, 189.7295] | -25.9 [-116.5, 62.8] |

In-sample (046): burst vs calm 213 vs 111 bp early, 120 vs −11 late, 98 vs −79 in 2022.

## Instrument

- **v_data**: OK — `{"max_gap_in_window": {"ZEC": "0 days 00:15:00", "XRP": "0 days 00:15:00", "SOL": "0 days 00:15:00", "LINK": "0 days 00:15:00", "NEAR": "0 days 00:15:00", "AAVE": "0 days 00:15:00", "AVAX": "0 days 00:15:00", "LTC": "0 days 00:15:00", "BCH": "0 days 00:15:00", "DOT": "0 days 00:15:00", "BTC": "0 day`
- **i_neutral**: OK — `{"hash": ["9b32c28bcc825a8a", "9b32c28bcc825a8a"], "n": [48, 48]}`
- **ii_liveness**: OK — `{"burst_mult": 1.5317, "calm_mult": 0.7912, "dose": 1.936, "untagged": 0}`
- **iii_flag**: OK — `{"n": 48, "agreement": 1.0, "n_burst": 12}`
- **iv_entries**: OK — `{"sizer": {"n_arm": 48, "n_ctl": 48, "matched_share_of_ctl": 1.0, "only_arm": 0, "only_ctl": 0, "ok": true}, "placebo": {"n_arm": 48, "n_ctl": 48, "matched_share_of_ctl": 1.0, "only_arm": 0, "only_ctl": 0, "ok": true}}`

## Caveats

- nothing is adopted; promotion waits for the 036 cost model and is the user's decision
- Costs: backtest fee + liquidity cap; 15 bp/side in the mechanism table. Bursts are likely high-slippage moments.
- One window; the width book's P&L on 09-07..11-05 was seen in earlier forward checks (not the burst split).
