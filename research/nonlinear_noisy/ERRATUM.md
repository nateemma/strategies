## ERRATUM 2026-11-10: claim 1 (registered test ill-posed); exploratory κ sweep

The registered claim-1 test compared false-crossing rates at the EMA's *lag*. Lags are integer medians and
tie across spans (several spans at lag 0). The Kalman trend curves also lie at negative lags, crossing before the
centred reference. So the interpolation was degenerate: it picked the noisiest span at lag 0, or found no
overlap. The reported "18–32% more false crossings at matched lag" is that artefact, not a property of the filter.

**Corrected comparison** (exploratory, after the verdict; `results/frontier_kappa.json/.html` adds
κ = q_vel/q_level ∈ {1e-3, 1e-2, 1e-1, 1}): at EQUAL false-crossing rate, the trend filters cross EARLIER than
EMA in every era.

| family | bars earlier (span 12 / 24 / 48) |
|---|---|
| KF level | ≡ EMA (0) |
| KF trend, κ = 1e-3 | 2–3 / 6–8 / up to 17 |
| KF trend, κ = 1e-2 | 4–5 / 12–14 |
| KF trend, κ = 1e-1 | ~10 / – |
| robust trend | 1–2 / ~5 / up to 12 |
| ZLEMA | 5–6 / 9–11 |

98–99% of crossings matched a reference crossing.

**So:**
- Claim 1, read as *less lag for the same whipsaw*, HOLDS for lag-compensated smoothers.
- Plain ZLEMA does as well, so the gain comes from velocity/lag compensation, not from Kalman filtering itself.
- The filtered LEVEL still lags close like an EMA of the same span (~7–8 bars visually at turns). It is the
  fast/slow crossover that is earlier.
- Whether earlier crossovers carry P&L is UNTESTED here. 038 (Holt trend timing below costs) and 047 (crossing
  value = the trade's own return) suggest not.
- The registered verdict file is unchanged. This erratum supersedes its claim-1 line.

## Addendum 2026-11-10: do the earlier crossovers pay? No

`crossover.py`, rule `preregistration_crossover.json` (4e064334), results `results/crossover.json`, 20 s.

**S1, crossovers traded long-only** (next-bar opens, 30 bp round trip, 10 alts, 2022 → 2026-09):
- Almost every configuration loses. EMA is net positive only in the 2023–24 bull era at spans ≥ 32, where
  buy-and-hold made +1.29 (mean log return per pair).
- At equal whipsaw rate, the earlier Kalman crossovers earn LESS than the EMA. They also trade 1.7–2× as often at
  the same false rate, so they pay more costs.
- Example, span 24, net log return per pair in the early era: KF κ = 1e-3 −2.56 vs the equal-whipsaw EMA −0.35;
  κ = 1e-2 −3.51 vs −1.01.
- ZLEMA edges the equal-whipsaw EMA only at span 24 in E0 / late, both still losing (−1.70 vs −1.77;
  −3.47 vs −3.63).
- No row passes (net > 0 and > the equal-whipsaw EMA in every era).

**S2, crossover state at the width book's signal bar** (047 rule): nothing passes. The best decile-stratified
gains are about +1 against p99s of 4–13.

**S3, crossover state as a gate** (045 stage 3): nothing passes. The gates keep 20–39% of trades.

**Conclusion:** earlier crossovers are real (erratum above) but they don't pay. Crossover trading on these alts
loses to costs, and the extra responsiveness adds trades without adding edge.
