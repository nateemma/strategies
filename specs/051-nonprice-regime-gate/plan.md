# Implementation Plan: Non-price market regime gate (051)

**Spec**: [spec.md](spec.md) · **Literature**: [literature.md](literature.md) · **Research**: [research.md](research.md) ·
**Tasks**: [tasks.md](tasks.md)

## Summary

An offline screen: no backtests, no strategy or Framework change. Steps:
1. Fetch the free non-price sources 035 lacks.
2. Build ONE causal market-regime table on the 15-minute grid (2021-01 → 2026-09).
3. Pre-register about a dozen gates and one equal-weight composite, with signs from the literature check.
4. Score each on 045's 1583 width-book trades with 045's stage-3 rule, 049's baselines, the best price-only gate, a
   single-episode check and the B25 false-alarm check.
5. Score the same variables as sizer splits with 047's stage-1 rule.

## Technical context

- **Code:** Python 3.12 (`../../.venv`), pandas, numpy. It reuses:
  - `research.new_inputs.{fetch,sources}` (035 archive fetcher and parsers);
  - `research.indicator_voi.{stats,stage3}` (045 rule and shift null);
  - `research.crossing_voi.stage1.score` (047 sizer rule).
- **Data:**
  - local 035 archives (alts: global spot, premium, metrics);
  - fetched: UM funding for the alts, BTC and ETH, 2021-01 → 2026-08; BTC/ETH spot, premium and metrics; F&G;
    DefiLlama total stablecoins; Yahoo ^VIX, ^GSPC, DX-Y.NYB.
- **Compute:** CPU only, minutes. The scripts refuse while a freqtrade job runs.
- **Code location:** `research/nonprice_gate/` (`common`, `fetch`, `dataset`, `screen`, `report`, tests). Raw data stays
  in `user_data/data/external/` (uncommitted); `results/regime.feather` is not committed (size).

## Constitution check

| Principle | How it is met |
|---|---|
| I. Deployment regime | Every era is scored. B25, the latest bear, is an explicit check. |
| II. Persistence (non-negotiable) | 045's rule needs a pass in E0, early and late. |
| III. Learnability ≠ edge | Scored on realised width-book net per trade (5 bp), not a forecast metric. |
| Pre-registration | `preregistration.json` is committed before `screen` runs; `screen` refuses otherwise. |
| One heavy job | `C.refuse()` checks for freqtrade jobs. Live bots are untouched. |

## Design (data model)

**Regime table** (`results/regime.feather`): one row per 15-minute bar `date` (freqtrade open stamp; the value is known
at the bar close `date + 15m`). Columns are market-level:

| Column | Definition | Alignment |
|---|---|---|
| `fund_alt` | median over alts of the last settled funding rate | settlement `calc_time` ≤ bar close |
| `fund_btc` | BTC last settled funding rate | same |
| `basis_alt` | median over alts of the 24 h mean premium-index close | same-stamp kline |
| `oi7_alt` | median over alts of the 7 d log change of coin open interest | metrics snapshot + 5 min ≤ close, stale > 60 min → NaN |
| `ls_alt` | median over alts of the account long/short ratio | same |
| `taker_alt` | median over alts of the 24 h perp taker long/short volume ratio (log) | same |
| `spot_taker_alt` | median over alts of the 24 h global-spot taker buy share | same-stamp kline |
| `fng` | Fear & Greed value for day D | from D+1 00:00 UTC |
| `stable30` | 30-day log growth of total stablecoin supply (USD) | from D+1 00:00 UTC |
| `spx_ma200` | log(SPX close / 200-day mean) | close of day D from D+1 00:00 UTC |
| `vix` | VIX close | same |
| `dxy252` | 252-day log change of DXY | same |

Derived transforms are trailing and causal only:
- `z90(x)`: (x − trailing 90 d mean) / trailing 90 d std, with at least 10 days of data;
- `rank365(x)`: trailing 365 d percentile rank, with at least 30 days of data.

**Gate**: `{id, column, transform, hostile_when, threshold, family, hypothesis, source}`. The bit is 1 = keep, 0 = cut,
−1 = undefined.
**Composite**: equal-weight mean of signed `2·rank365 − 1` over the pre-registered components. Hostile when the mean
is > 1/3.

## Scoring

Rows are taken from `screen.json`. For each gate:
- **045 stage-3 rule:** kept = 1; gain and p95 of 1000 circular shifts per era; PASS if gain > max(0, p95) in every era.
- **Coverage:** ≥ 95% defined bits per era (SC-001), else EXCLUDED.
- **Reported:** E0 loss avoided, 2023–26 gain forgone, B25 forgone (FALSE_ALARM if > 0), E0 per-month loss avoided
  (SINGLE_EPISODE if one month carries > 60% of the positive monthly loss avoided).
- **CANDIDATE:** PASS, not excluded, not a false alarm, not single-episode, and E0 gain greater than both:
  - the best baseline (049 B1 / B2, recomputed);
  - the best price-only gate (049 G3 breadth, E0 +8.29 USDT/trade).
- **Overlap** (any PASS): Spearman with BTC atr_pct_roll and BTC drawdown, and the E0 gain within BTC-atr terciles.
- **Sizer view:** 047 `stage1.score(bit, fwd_ret, …)` per variable, using the variable's median split.

## Truncation test (FR-002)

The table is rebuilt from raw data cut at 20 random times; at each cut, every column's rows up to the cut must equal the
full build. The test is cheap because the build is vectorised and the cut drops raw rows after the cut, not table rows.

## Complexity

None beyond the spec. The composite is not fitted.
