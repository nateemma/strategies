# 051 non-price market regime gate

The spec is in `specs/051-nonprice-regime-gate/` (spec, plan, literature check, research, tasks). The pre-registration
was committed in 90f647f5, before any gate statistic was computed.

**Verdict: NO_CANDIDATE.** None of the 12 pre-registered non-price gates, nor the equal-weight composite, passes 045's
every-era rule, and none of the 12 sizer splits passes 047's rule. Table: [report.md](report.md).

## What was found

- **The instrument works:**
  - the liveness controls behave (ctl_fwd passes, ctl_random fails);
  - the truncation test passes on 20 cuts, checking every row up to each cut, not only the cut row.
- **There is no other usable hostile bear.** B25 (2025-10-06 → 2026-07-01, BTC −54%) has 314 trades and the book made
  +328 USDT over them. B25 is the false-alarm check: 11 of the 13 non-baseline gates "cut" profitable B25 trades
  (forgone > 0).
- **Every gate that avoids 2022 losses gives up about as much or more in 2023–26:**
  - **L4 OI collapse** (7-day OI z < −1): avoids +2105 USDT in 2022 and forgoes +2439. Its E0 gain +3.69 is just under
    the p95 of +3.80, and it fails early and late.
  - **L5 account long skew** (z > 1) is the nearest miss:
    - E0 +3.66 > p95 2.90 and late +1.65 > p95 0.98; it even cut LOSING B25 trades (−621);
    - but early is −2.09, so it fails the every-era rule;
    - it is below the +8.29 price-only bar in any case.
  - **Q1 stablecoin supply shrinking** (strongest literature prior): cuts 69% of 2022 trades, with an E0 gain of −0.39.
    The 2022 trades it kept were no better than the ones it cut.
  - **Macro gates act as calendar switches:** M2 (dollar rising) cuts all of 2022; M1 (SPX below its 200-day MA)
    cuts 86% of it. Neither selects better trades.
  - **S1 greed** never fires in 2022. **C1 composite** keeps 97% of trades and does nothing.
- **Data:** the perp taker ratio is blank in Binance's early-2022 metrics files, so L6 is EXCLUDED (64% E0 coverage).

**Reading:** within 2022, the book's losing trades are not concentrated in leverage-, liquidity-, sentiment- or
macro-hostile states that free daily or 15-minute data can see. Where a gate does select (L4, L5), it doesn't hold in
2023–24.

## Run

Run from `user_data/strategies`, with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m` before each command:

```bash
research.nonprice_gate.fetch            # daily (F&G, DefiLlama, Yahoo), UM funding, BTC/ETH archives -> data/external
research.nonprice_gate.dataset --truncation 20   # results/regime.feather (not committed, 39 MB), coverage, truncation
research.nonprice_gate.screen           # refuses unless preregistration.json is committed; results/screen.json
research.nonprice_gate.report
```

**Raw data:**
- `user_data/data/external/um_funding/` (816 checksummed archives), plus BTC/ETH under `global_spot`, `um_premium` and
  `um_metrics` (035's manifest);
- `daily_051/` with `manifest_051.json`. These files have no published checksum, so the manifest records the sha256 of
  the stored body; F&G and DefiLlama histories can be restated.

The regime table (`dataset.py`) is causal and reusable for any later market-state study.
