# Research: Cash-Hurdle Return Goals

## R1. Which rate is "cash"?

- **Decision**: US 3-month Treasury bill, secondary market, daily (FRED series `DTB3`, percent per year, discount
  basis), fetched 2026-12-16 with the owner's permission: 2021-01-04 .. 2026-12-14, 1,551 rows, 64 blank (market
  holidays).
- **Rationale**: the standard low-risk dollar benchmark; daily, public, free, versioned by date; a money-market fund or
  the fed funds rate track it within a few tenths of a point.
- **Alternatives**: fed funds effective rate (slightly higher, not directly investable for a person); a money-market
  fund yield (no single public daily series); a fixed number such as 4 % (ignores the 2023-24 vs 2025-26 difference,
  5.0 vs 3.8-4.1 %).

## R2. How is the cash return of a period computed?

- **Decision**: cash %/yr of a period = the mean of the daily rate over every calendar day of the period (blank and
  weekend days carry the last published rate forward). A half's cash = the mean over the union of its folds' test days.
- **Rationale**: the books are reported as simple %/yr = profit / 10,000 / years, with years = days / 365.25; the mean
  annual rate over the same calendar days is the same kind of number (simple, not compounded), so "excess" is a plain
  difference. The discount-basis vs investment-yield difference (~0.1 point at 4-5 %) is far inside the 3-point margin
  and is stated in the output.
- **Alternatives**: compounding daily (would mix a compounded benchmark with simple book returns); end-of-period rate
  (ignores changes inside the period).

## R3. Half and fold dates

- **Decision**: from the walk-forward plans: early = f00-f07 test windows 2023-01-01 .. 2024-12-21, late = f08-f14
  2024-12-21 .. 2026-09-07 (end exclusive); blind fold f15 = 2026-09-07 .. 2026-12-06. Each fold's dates are read from
  its plan, not hard-coded.
- **Rationale**: the books' YEARS per half (`tiers.YEARS`: 8 x 90 / 365.25 and 7 x 90 / 365.25) are exactly these
  windows.

## R4. Where the candidates' per-half figures come from

- **Kraken g03 and E2**: `research/kraken_maker/out/verdict_m1.json` (1-minute simulation, Kraken fee tiers, maker legs
  for E2), seeds 1 and 2; 15-minute figures from `verdict_part2.json` reported beside them.
- **binance.us cs_aro, all3k, w_free**: rebuilt from the committed fold results with the shared trade reader
  (`research.wfilter.judge.trades`: cs_aro / cs_aro_r2, cs_aro_all3k / cs_aro_all3k_r2, w_free (no model, one run)),
  %/yr = profit / 10,000 / years per half at the backtest's own costs (0.10 % a side). Marked PROVISIONAL: US live costs
  (depth) are not yet in (the cost gate).
- **Alternatives**: copying numbers from memory (not traceable; rejected).

## R5. Where the floor is reported

- **Decision**: a function `add_floor(per_half_pct, periods)` returns a `cash_floor` block (per half: book, cash,
  excess, met; overall met; basis text; margin; rate source). The maker verdicts (`mk`, `m1`) add it to their JSON; the
  restatement uses it for every candidate; the record-result skill requires the block (or the same numbers) in every
  new verdict's report.
- **Alternatives**: retro-editing every old verdict file (spec FR-010 forbids changing earlier contents).
