# Data model: 046 burst sizer

## Burst flag (per signal row / trade)

- `burst = dymi_period[t] < 14` on the signal row t.
- NaN at the start of data counts as calm.
- Carried as the suffix `:burst` / `:calm` on `enter_tag`, after any `:agree` / `:disagree`.

## Fold share (per fold class)

`BURST_SHARE` s ∈ (0, 1):

| Fold | s |
|---|---|
| f00 | 045's E0 share |
| f01–f14 | burst share of the E0 trades plus the recorded w_free trades of every earlier fold |
| E0 quarters | 0.25 |

The weights are `m_hi = 2/(1+s)` and `m_lo = 1/(1+s)`.

The table is written to `research/burst_sizer/shares.json` with each fold's n and n_burst.

## Arms (plan run ids)

| run id | class base | folds | role |
|---|---|---|---|
| w_free | NNNC_W_FREE (recorded) | f00–f14 | control |
| bs_free | NNNC_BS_FREE | f00–f14 | sizer |
| bs_neutral | NNNC_BS_FREE_NEUTRAL (weights 1/1) | f00, f08 | instrument (i) |
| bs_placebo | NNNC_BS_FREE_PLACEBO (hash flag) | f00–f14 | placebo |
| w_free_y22 | NNNC_W_FREE_Y22 | 4 × 2022 quarters | E0 control |
| bs_free_y22 | NNNC_BS_FREE_Y22 | 4 × 2022 quarters | E0 sizer |
| bs_cs_free | NNNC_BS_CS_FREE (cs_free thresholds) | f00–f14 | exploratory |

## Outputs (research/burst_sizer/)

- `preregistration.json`: rule (R6), checks (R7), shares source, placebo seed, ratio, arms.
- `shares.json`: per-fold s, n, n_burst.
- `instrument.json`: checks i–v with values and ok.
- `verdict.json`:
  - verdict: PASS / FAIL / INCONCLUSIVE / INSTRUMENT_FAILED;
  - judge_one outputs (bs_free vs w_free, placebo vs w_free, bs_cs_free vs cs_free);
  - E0 delta;
  - rule_commit.
- `report.md`: per arm and half, pp, trades, mean stake vs w_free, realised burst/calm stake ratio, burst
  share, capped burst entries, burst vs calm per-trade profit, 15 bp sensitivity, and the correlation of
  the burst with atr_pct_roll and with ARO agree.
