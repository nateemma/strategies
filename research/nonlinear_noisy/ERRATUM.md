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
