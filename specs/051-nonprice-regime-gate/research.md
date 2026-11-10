# 051 research decisions

**R1 Literature (FR-007).** See [literature.md](literature.md).
- **Decision:** signs come from its summary table.
  - Hostile: high funding / basis z (crowded long); negative 30-day stablecoin growth (liquidity / credit); OI
    collapse; extreme long skew; persistent taker selling; F&G ≥ 75 (contrarian, low confidence); SPX below its
    200-day MA; DXY rising over 12 months.
  - VIX is registered FRIENDLY when high (Nagel 2012: reversal returns rise with VIX).
- **Rationale:** the literature is thin, so signs come from mechanism and are fixed before any statistic. Only the
  pre-declared sign counts.
- **Alternatives:** testing both signs per variable as confirmatory (rejected: doubles multiplicity; the opposite sign
  is reported descriptively only).

**R2 Another bear era (user question).**
- **Decision:** keep E0 = 2022 as the hostile era and add B25 (2025-10-06 → 2026-07-01, BTC −54%, book profitable) as a
  false-alarm check.
- **Rationale:**
  - May–Jul 2021 has no width-book trades: on binance.us only SOL, LTC and BCH traded, and metrics start 2021-12.
  - Global-spot substitution would change the instrument (volume, liquidity cap).
- **Alternatives:** a 2021 width book on Binance global data (deferred; a separate study if wanted).

**R3 Thresholds.**
- **Decision:** natural levels or causal trailing z90 / rank365, with no 2021 fit (the metrics start 2021-12).
- **Rationale:** no fitting period is needed, and the gates can be computed identically live.

**R4 Macro source.**
- **Decision:** the Yahoo chart API (public JSON) for ^VIX, ^GSPC and DX-Y.NYB.
- **Rationale:** FRED timed out from this host, and stooq serves a JavaScript bot challenge, which we don't bypass.
- **Caveat:** no published checksum; the sha256 and fetched_at are recorded in `manifest_051.json`.

**R5 Daily alignment.**
- **Decision:** a value dated D (F&G, stablecoins, macro close) is usable from D+1 00:00 UTC.
- **Rationale:** this is conservative. US closes are at 20:00–21:15 UTC, so a value is never used before its
  publication time, under any DST.

**R6 Market aggregation.**
- **Decision:** median across the alts with data, requiring ≥ 6 alts (035's MIN_PAIRS); BTC is kept separately.
- **Rationale:** a regime is market-wide, and a gate on one alt's own positioning was 035's per-trade screen.

**R7 Price-only bar.**
- **Decision:** the best E0 gain of a 049 / 050 market-level gate keeping ≥ 20% of E0 trades. That is 049 G3
  breadth_vel_pos, E0 +8.29 USDT/trade (it failed early and late).
- **Rationale:** the spec requires beating price-only gates on 2022; the share floor excludes 050's tiny-kept artefacts.
