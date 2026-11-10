# Data model: 049

- **FilterState** (library): per filter, a dataclass (KFState x/P/prev_bar/R; IMMState X/P/mu; BOCPDState
  prob/mu/kappa/alpha/beta; MSState xi; PFState H/S/W), plus prev_bar (absolute 15m bar index).
- **Fit** (`params.json`): {pair: {filter: {params…, loglik, converged, n_bars, fallback}}, fit_range}.
- **Series** (`results/filters/<pair>.feather`, gitignored): date plus one column per filter output, and a
  warm-up flag.
- **Frontier row** (`frontier.json`): family, span, era, n_cross, lag_median, false_rate.
- **Projection row** (`projection.json`): 047 key → BA per era (projection, 047 mech); the survivor's split.
- **Quantity row** (`quantities.json`): name → 047 stage-1 fields, plus rho_atr, rho_burst, beyond-dymi
  stratified gain.
- **Gate row** (`gates.json`): name → kept share per era, gain, p95, pass, loss avoided, gain forgone.
- **Verdict** (`verdict.json`): verdict, candidates [{name, label}], claims {1, 2, 3: {holds, evidence}}.
