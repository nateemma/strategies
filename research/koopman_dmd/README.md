# 050 Koopman / DMD

Spec `specs/050-koopman-dmd/` (with `literature.md`). Rule `preregistration.json` (61d2bc60). Report `report.md`.
Source: the user's Google Doc on modelling non-linear systems (Lyapunov, CBF, Koopman/EDMD, Neural ODE, PINN).

```bash
cd user_data/strategies; P="PYTHONPATH=.:evaluation ../../.venv/bin/python"
for m in params series stoprule projection quantities gates verdict report; do $P -m research.koopman_dmd.$m; done
$P -m research.koopman_dmd.unitcircle --pair SOL --days 14
```

## Library `utils/KoopmanDMD.py`

**Estimator:** online EDMD with exponential forgetting (half-life 960 bars) and ridge regularisation, on a 10-observable
causal dictionary (4 return delays, 2 squared-return terms, an MA spread, a volume term, 2 cross-terms), or on a
returns-only AR(4) dictionary.

**Outputs per bar:**
- spectral radius;
- the dominant mode (modulus, period, damping);
- the volatility mode (modulus, amplitude);
- energy share;
- the K^k projections;
- one-step predictions.

**Behaviour:** state is carried, so chunked == batch; it is causal. SOL's full history takes 10 s; a one-candle update
takes about 0.1 ms.

## Result 2026-11-10: NO_CANDIDATE

**Stop rule:** the non-linear lift does NOT add information. The full K's out-of-sample one-step R² for the next return
is −0.08 / −0.87 / −0.23 (E0 / early / late), against about 0 for the AR(4) K and for zero. For squared returns it is
also worse than an AR(1) of squares. The lifted operator overfits.

**(a) Projections:** sign BA 0.45–0.54, mostly below the AR(4) baseline; no split passes.

**(b) Spectral quantities:** none pass. The nearest is the volatility-mode amplitude, the literature's priority:
- it passes late (raw +5.01 vs p99 3.81; stratified +3.40 vs 3.37);
- it fails in 2022 (raw +2.10 vs 5.51; stratified +1.26 vs 4.53);
- it correlates 0.34 with RV96, and its partial ρ(net | atr) is +0.04 / +0.19 / +0.14.

The dominant mode is almost always real (the MA-spread persistence), so the "period" is degenerate. No baseline passes
either. The burst again passes raw but not stratified.

**(c) The source's eigenvalue rule** (dominant |λ| ≥ 1 with Im > 0) never fires (0% of trades). Spectral radius ≥ 1
occurs on 0–2% of trades, and "decaying" on 98–100%. No gate passes.

**Not tested, with reasons:** Lyapunov / CBF (stability and safety tools, not signals), Neural ODE (regular bars),
PINN (no governing PDE).

**Reproducibility:** a from-scratch recompute is identical.

## Addendum 2026-11-10: proper cross-sectional DMD (Mann & Kutz 2016), incl. a regime gate. No pass

`xsdmd.py`, rule `preregistration_xsdmd.json` (82b0a385), results `results/xsdmd.json`, 157 s.

**What "proper" means (Mann & Kutz):** the matrix is assets × time (log prices of the 10 alts + BTC), with exact DMD
of rank K over a short sliding window. Direction comes from the reconstruction, the predicted change
Re Σₖ bₖψₖ(μₖ^ℓ − 1): the mode amplitude bₖ times the eigenvector loading ψₖ times the eigenvalue's growth. The
eigenvalue alone carries no direction. A test confirms this: a growing mode with a negative loading predicts DOWN.

**S1, standalone long-only** (15m / 4h / daily; full (m, ℓ) grid; Mann & Kutz's walk-forward hot-spot selection;
15 bp per side on weight changes):
- No (bar, ℓ) has adaptive DMD positive in every era AND above momentum.
- Directional hit rates are 0.48–0.52.
- DMD agrees with momentum on sign only 48–56% of the time, so it isn't momentum, but it isn't better.
- Equal-weight buy-and-hold per era: −1.7 / +1.3 / −0.5.
- Without the thin pairs: same picture.

**S2, 15m width-book filter** (m 96 / 384 / 960, ℓ 16 / 48):
- As a gate: kept trades do worse than the book in 2022 (−4.6 … −7.7 USDT per trade).
- As a quantity: nothing passes the decile-stratified test in both late and E0.

**S3, market regime gate** (user question): the DMD of the last completed daily / 4h bar, on the market mean or the
trade's own pair.
- Every config keeps worse-than-book trades in 2022 (−0.2 … −6.4 per trade).
- The best (1d m8 ℓ3 mkt) avoids 1.1k of 2022 losses but forgoes 2.4k in 2023–26. Several make 2022 worse.
- The market mode explains only ~10% of the prediction.

**Conclusion:** done the published way, at 15m, 4h or daily, DMD gives neither a tradeable direction nor a useful
regime gate on these alts.
