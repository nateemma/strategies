# Data model: 048

- **Forward plan**: the b150w plan fields, plus `fwd_note`, `model_source`, and one fold `fwd1` (R1).
- **Forward trade** (from `evaluation.pool`): pair, open_date, close_date, stake_amount, profit_abs,
  profit_ratio, enter_tag; derived fields: `burst_tag` (tag ends with `:burst`) and `burst_recomputed` (R3).
- **instrument.json**: {i, ii, iii, iv, v: {measured values, ok}, ok}.
- **reading.json**: reading, per-arm pp and trades, n_burst, diff_pp, diff_usdt, ci90, placebo_diff_pp,
  realised multipliers, capital ratio, blocked share, mechanism table (5 and 15 bp), rule_commit.
