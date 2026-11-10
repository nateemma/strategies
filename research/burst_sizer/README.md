# 046 dymi_period burst sizer on the w_free width book

045 found that a width-book entry whose signal bar is in a DYMI volatility burst (`dymi_period < 14`) earns
more per trade in every era. This study stakes those entries 2× the calm ones, capital-neutral at the burst
share, on the model-free w_free book. It is judged against the recorded w_free run with the harness's sizer
rule plus paired IMPROVED, a placebo and E0. Spec: `specs/046-dymi-burst-sizer/`. Rule:
`preregistration.json`. Mixin: `NNNC/_burst_sizer.py`.

## Run

From `user_data/strategies`: `PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_sizer.<step>`.

1. `shares` → shares.json (expanding burst share per fold from the 037 cache; no P&L)
2. `build` → NNNC_BS_* classes and plans; model keys asserted equal to the bases'
3. `run [--arm A] [--user-approved]` → fold backtests, sequential. **Refuses while the 036 cost gate is
   closed** unless the user lifts the NNNC suspension.
4. `instrument` → checks i–v (neutral ≡ w_free, liveness, flag = cache, entries, capital)
5. `judge` → verdict.json, then `report` → report.md

## Traps

- On w_free the liquidity cap already gives burst trades ~1.2–1.3× the stake of calm ones (more volume in a
  burst), so a per-trade USDT split overstates the burst effect. Read the per-stake (`*_ret_bp`) columns.
- Per-fold shares from the previous fold alone swing (f02 has 17 trades → s = 0.51); the expanding share is
  stable at 0.24–0.28.
- Tags gain a `:burst` / `:calm` suffix after any `:agree` / `:disagree`; WidthSizerMixin's `stake_weight`
  sees the stripped tag.

## Result 2026-11-10: INSTRUMENT_FAILED (no P&L read)

The user lifted the NNNC suspension for this study. All arms ran (12 min). Checks i, iii, iv, v pass;
ii (burst stake > calm stake on >= 95% of folds) fails at 13/15: f09 (5 burst trades) and f10 (1) have burst
stake ratios 0.61 / 0.44.

Diagnosis (stakes only, bs_free vs w_free matched trades): the mixin works, but the liquidity cap absorbs the tilt.
- w_free's stake is capped below the 900 base on 67% of trades (median 418).
- burst trades: realised multiplier mean 1.23 (intended 2/(1+s) ~ 1.58); 57% unchanged (cap binds).
- calm trades: mean 0.94 (intended ~0.79); 67% unchanged (cap below even the reduced stake).
- Realised burst/calm tilt ~1.3x, not 2x. In f09/f10 every burst trade was capped, on low-cap pairs, so the
  raw mean-stake ratio reflects pair mix, not the sizer.

The test as built under-doses the hypothesis; a fix needs the user's choice (re-registration) before any P&L is read.

## Amendment b150 result 2026-11-10: INSTRUMENT_FAILED (no P&L read)

preregistration_b150.json (4dce43aa). Checks i (neutral == w_free_b150), ii (amended: 13/13 eligible folds live,
burst x1.481 / calm x0.824, dose 1.80 -- as the offline cap simulation predicted), iii and v pass. iv fails:
bs_free_b150 matches 97.45% of w_free_b150's entries (< 98%); bs_placebo_b150 matches 99.80%.

Diagnosis (dates and stakes only): the 25 control-only entries fall on clustered market-wide burst days
(2024-01-03, 2024-08-05, 2025-10-10, ...). The sizer arm's open stake there is 1470-1785 vs the 1650 tradable
wallet (18/25 >= 1500), so freqtrade has no balance for the next entry; the rest are knock-on (one trade per pair).
The control never exceeds 10 x 150 = 1500. The sizer is capital-neutral per trade on average but NOT at each moment,
because bursts cluster in time; the placebo's hash flag does not cluster, so it never hits the ceiling.
