# Research decisions: 050

Literature refs are in [literature.md](literature.md). Most are cited from recall; four abstracts were opened.

## R1 Estimator: online EDMD with exponential forgetting

- **Decision**: per bar t, with ψ_t the dictionary at bar t:
  - update the sufficient statistics A ← λA + ψ_tψ_{t−1}ᵀ and G ← λG + ψ_{t−1}ψ_{t−1}ᵀ, with λ = 0.5^(1/960)
    (half-life 960 bars = 10 days);
  - K_t = A (G + ρI)⁻¹ with ridge ρ = 1e-3 · tr(G)/n;
  - eigendecompose K_t.

  **Gaps:** a gap or NaN breaks the pair, so ψ_{t−1} is unset and no update is made. A fit whose
  cond(G + ρI) > 1e8, or with fewer than 480 effective samples, gives NaN outputs.
- **Why**: online DMD as windowed / forgetting RLS ([online DMD, Zhang et al.]). It costs constant time per bar
  and is chunk-invariant. Ridge is the literature's Tikhonov EDMD; at n = 10 a separate rank truncation is
  unnecessary (recorded).
- **Note (analyze A1)**: EDMD with a fixed dictionary IS a ridge VAR(1) on the lifted observables (literature §2).
  The spec's "K vs ridge VAR(1) on the same dictionary" is therefore an identity. The stop rule (R3) instead tests
  whether the non-linear lift adds information over a linear (returns-only time-delay = AR(4)) dictionary.

## R2 Dictionary (fixed, causal, scaled by 2021 statistics)

ψ_t has n = 10 observables:
- the 4 return delays: r_t, r_{t−1}, r_{t−2}, r_{t−3}, each scaled as u_t = r_t / σ_r;
- 2 squared-return terms: u_t² − 1, u_{t−1}² − 1;
- an MA spread: m_t = (log close_t − EMA48(log close)_t) / σ_m;
- a volume term: v_t = (log(1 + vol_t) − μ_v) / σ_v;
- 2 cross-terms: u_t·v_t and u_t·m_t.

**Scaling:** σ_r, σ_m, μ_v and σ_v come from the pair's 2021 data if it has ≥ 90 days of it, else the log-median of
the qualifying alts (049's rule; no 2022 data used). The EMA state is carried.

**Baseline dictionary (AR):** the 4 return delays only.

## R3 Stop rule (spec FR-004b, interpreted per R1)

- **Statistic**: the online one-step R² of the return observable u_{t+1} per era, on all non-warm-up bars 2022-01 →
  2026-09-06 of the 10 alts, for three forecasts:
  - the full-dictionary K;
  - the AR(4) K;
  - zero.
- **Reported too**: the R² of the squared-return observable for the full K vs an AR(1) of squares.
- **Rule**: "the lift adds information about returns" iff the full K's return R² > the AR(4) K's AND > 0, in every
  era.
- **If not**: the report states that the Koopman spectra here are those of a linear VAR on returns plus
  volatility-clustering terms. Screens (b) and (c) still run, as tests of those spectra.

## R4 Spectral quantities (screen b)

At the signal bar:
- spectral radius ρ(K);
- dominant modulus (largest |λ|; within a conjugate pair, the one with Im ≥ 0);
- log dominant period: 2π/|arg λ|, capped at 10,000 bars for real λ;
- dominant damping −ln|λ|;
- volatility-mode modulus and amplitude, where the volatility mode is the eigenvector with the largest share of
  |v|² on the two squared-return observables (the literature's priority);
- dominant mode energy share |b_dom|·‖v_dom‖ / Σ, with b = V⁻¹ψ_t.

**Rule**: 047 stage 1. Kept side on early; raw and decile-stratified (fwd_ret 24) gain > p99 in late AND E0;
1000 shifts, seed 50. Controls: positive fwd24 bit; random bit (seed 5000).

**Baselines, scored identically**:
- rolling AR(1) of u (EW, same λ);
- VR16 (EW variance of 16-bar returns / (16 × EW variance of 1-bar returns));
- RV96 (std of the last 96 returns);
- GARCH(1,1) persistence α + β, refit monthly on the prior 30 days;
- atr_pct_roll;
- the burst.

**Reported**: Spearman with every baseline; partial Spearman with atr_pct_roll (rank residuals); gain within burst
strata.

## R5 Projection (screen a)

- **Statistic**: the projected cumulative k-bar log return P_k = σ_r Σ_{j=1..k} (K^j ψ_t)[u_t], for k ∈ {4, 16, 48},
  for the full K and for the AR(4) K.
- **Truth**: the trade's own k-bar forward log return from the signal bar (cache close).
- **BA per era**: of sign(P_k) vs sign(truth).
- **Split**: keep the trades with P_k > 0 (the source: "hold long while the projected path slopes up"), scored with
  045 stage 3 (gain > 0 and > p95 in every era).
- **Lead**: requires the split to pass AND BA(full) > BA(AR) in every era.

## R6 Eigenvalue gates (screen c)

The gate states at the signal bar (ON = keep):
- **C1, the source's literal rule:** the dominant eigenvalue has |λ| ≥ 1 AND Im λ > 0. Under R4's conjugate
  convention this means "the dominant mode is oscillatory with |λ| ≥ 1".
- **C2:** spectral radius ≥ 1.
- **C3:** dominant |λ| < 1 (decaying).

Each is computed on the trade's own pair and on BTC, giving 6 gates. **Rule**: 045 stage 3 with the side ON. A
CANDIDATE must also beat 049's best baseline E0 gain (max of B1, B2 in `research/nonlinear_noisy/results/gates.json`).

## R7 Visualization

**Plot** (`StateFilters/KD_KoopmanPlot.py`, plot only, via a Rolling-style cached driver):
- **Main**: close, plus projected close at t + 16 (full K and AR(4)) drawn at t + 16.
- **Panels**:
  - ρ(K) and the dominant modulus, with a line at 1;
  - log dominant period;
  - damping;
  - volatility-mode modulus and amplitude;
  - the C1 gate state;
  - AR(1) and VR16.

**Unit-circle page** (`research/koopman_dmd/unitcircle.py --pair SOL --days 14`): plotly frames every 4 bars, all
eigenvalues on the complex plane with the unit circle, and a time slider.

## R8 Verdict

INSTRUMENT_FAILED (controls or the recovery test fail) / NO_CANDIDATE / CANDIDATES (SIGNAL from (a), SIZER from
(b), GATE from (c)), plus the stop-rule outcome and answers to the source's two claims (projection; eigenvalue
regime rule).
