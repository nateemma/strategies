# Data model: 050

- **DMDState**: A (n×n), G (n×n), ψ_prev (n) or unset, EMA state, prev_bar, effective weight.
- **Scales** (`results/params.json`): per pair σ_r, σ_m, μ_v, σ_v; qualified / pooled.
- **Series** (`results/series/<pair>.feather`, gitignored): date, full-K and AR-K outputs (eigen summaries, P_k),
  one-step predictions, baselines, warm-up / condition flags.
- **Stop rule** (`stoprule.json`): R² per era (return: full / AR / zero; squared: full / AR1 of squares) and the
  outcome.
- **Screens**: `projection.json`, `quantities.json` and `gates.json` (rows as in 049).
- **Verdict** (`verdict.json`): verdict, candidates, stop-rule outcome, claims.
