# 050 Koopman / EDMD / DMD for a long-only 15m crypto reversion book: literature review

Scope: classifier/gate/sizer study, not P&L discussion. Date 2026-11-10.

**Provenance key.** [OPENED] = I fetched the page this session (in most cases only the arXiv abstract page, not the full text). [SEARCH] = seen only as a web-search snippet. [RECALL] = cited from memory, not verified this session; treat details as unverified. Grades: peer-reviewed / preprint / book / blog.

**Headline.** Evidence that Koopman/DMD machinery gives after-cost, out-of-sample value in financial markets is thin to absent in what I could verify. The DMD-in-finance papers I found are two small 2016 studies on equities. I found no crypto application. Mathematically, the user's proposal reduces to a regularised VAR(1) on a hand-built feature set, which our in-house findings (1)-(3) already cover.

## 1. What exists in finance

- **Mann and Kutz (2016)**, Quantitative Finance 16(11):1643-1655; arXiv 1508.04487. [OPENED abstract only; the PDF text would not parse, so test period, cost treatment and benchmark are UNVERIFIED]. Grade: peer-reviewed. The abstract describes DMD fitting a best-fit linear model to a portfolio of prices, giving short-term buy/sell/hold, with a learning step that tunes sampling and prediction windows ("trading hot-spots"). The abstract mentions no transaction costs, no out-of-sample protocol and no numbers. The window tuning is itself a selection step that needs a nested split. From recall only, the evaluation was on a small set of US equity sectors with no realistic cost model. Do not rely on that recollection.
- **Cui and Long (2016)**, Physica A 461:498-508, "Trading strategy based on dynamic mode decomposition: Tested in Chinese stock market". [SEARCH snippet only]. Grade: peer-reviewed. The snippet says a timing-only DMD strategy did well in sideways markets but lagged a moving-average benchmark in bull markets, and that they applied a Superior Predictive Ability test for data snooping. This is the one item I saw with a snooping correction. I did not verify costs or sample.
- **Graph-embedded DMD for stock prediction / trading** (HKBU, later Algorithmic Finance 2023). [SEARCH snippet, title only]. Grade: peer-reviewed. I have no results to report.
- **Crypto.** One search (Koopman/EDMD with cryptocurrency or bitcoin) returned only generic Koopman theory and an unrelated cryptosystem paper. I found no peer-reviewed crypto Koopman trading study. This is absence in one search, not proof of absence.
- **Hankel / HAVOK.** Brunton, Brunton, Proctor, Kaiser, Kutz (2017), "Chaos as an Intermittently Forced Linear System", Nature Communications; arXiv 1608.05306. [OPENED abstract]. Grade: peer-reviewed. Delay embedding plus SVD gives a linear model on the leading delay coordinates, with the low-energy coordinates acting as a heavy-tailed "forcing" that flags bursting events. Demonstrated on Lorenz, magnetic reversals, ECG/EEG and measles. It has no finance evaluation that I know of. Relevance: the "forcing predicts bursts" idea is conceptually adjacent to our only weak lead (volatility burst at entry). A plain rolling realised-vol / dymi_period burst feature is the baseline it must beat.
- **Verdict on Q1.** No verified after-cost, out-of-sample evidence. What exists is equity-timing demonstrations from the DMD community. Evidence strength: weak.

## 2. Relationship to classical tools

These are mathematical identities or near-identities (standard facts, [RECALL] unless noted).

- EDMD with a linear dictionary psi(x) = x gives K = Z2 Z1^+ , which is the least-squares VAR(1) coefficient matrix. Hankel-DMD on a scalar series is a companion-matrix AR(p) fit (least-squares linear prediction). Eigenvalues of K are the roots of the AR characteristic polynomial, so they carry the same information as AR coefficients and the sum/decay of autocorrelations.
- With a nonlinear dictionary (squared returns, MA spreads, cross terms) the fit is a linear regression of next-step features on current features. The 'new' content is the cross terms. Our finding (2) (540 indicator futures not forecastable beyond persistence) and finding (1) (LightGBM on lagged returns/indicators) already test a strictly richer predictor family than this.
- Koopman theory guarantees nothing here. EDMD convergence results (Korda and Mezic 2018, Automatica, "On convergence of EDMD to the Koopman operator", [RECALL], peer-reviewed) require a deterministic or controlled-noise system and a dictionary that spans an invariant subspace. Returns are close to martingale differences, where the Koopman operator of a noisy process is the transition expectation and the "approximately linear invariant subspace" premise has no empirical support. Williams, Kevrekidis, Rowley (2015), J. Nonlinear Science, EDMD [RECALL], peer-reviewed.
- **Is there anything new?** Possibly: (a) multi-variate cross-asset mode structure (what a 10-alt VAR captures; our xsec screen found little), (b) volatility-state observables (squared returns) whose slow eigenvalue is a GARCH-like persistence, which is already estimable by realised vol, GARCH, or the dymi_period feature. The eigenvalue of a squared-return observable is essentially the vol-clustering decay rate. Expect it to be collinear with atr_pct_roll (our in-house finding: high-vol entries are the best trades).
- **Baselines each Koopman quantity must beat** are listed in section 7.

## 3. Is the eigenvalue rule sound?

Assessment: largely ill-posed as stated.

1. **Direction is not in the spectrum.** Eigenvalues give growth/decay rate and rotation frequency. Sign of the expected move lives in the eigenvector components and the current state's projection onto them (the mode amplitudes). A real eigenvalue at 0.9 describes persistence of whichever sign the state has. So "dominant eigenvalue >= 1 with positive imaginary part signals a stable upward trend" is unsupported. The imaginary part of one member of a conjugate pair is a convention (the partner has the opposite sign), so its sign cannot mean up versus down. A complex pair means oscillation at some frequency, not a trend.
2. **|lambda| > 1 on standardized, stationary observables is mostly estimation error.** If the observables are (near-)stationary, the true spectral radius is below 1, and any |lambda| >= 1 in a rolling fit is sampling noise, a non-stationary dictionary element (MA spreads of cumulated price are close to unit-root), or a rank-deficient pseudoinverse. Interpreting it as "explosive regime" is a category error. Price-level or MA-spread observables do have unit-root behaviour in their level, and then lambda about 1 reflects random-walk drift/persistence, not a signal.
3. **Short-window spectral noise.** With a dictionary of d observables and a window of N bars, K has d^2 parameters, and the eigenvalues of an estimated non-normal matrix are far more sensitive than its entries (pseudospectra). Eigenvalue bias from observation noise is documented in the DMD literature (Dawson et al. 2016, Experiments in Fluids, "Characterizing and correcting for the effect of sensor noise in DMD", [RECALL], peer-reviewed; Hemati, Rowley et al. 2017 Theoretical and Computational Fluid Dynamics, "De-biasing the DMD for noisy data" [RECALL], peer-reviewed). Financial returns have signal-to-noise orders of magnitude lower than fluid data, so the problem is much worse.
4. **DMD literature on regime indicators.** Using eigenvalues as regime/stability markers is common in fluid and power-grid (oscillation damping) work, where the signal-to-noise ratio is high and the system is near-deterministic [RECALL]. I could not verify any finance study showing eigenvalue-based regimes beat simple volatility or autocorrelation regimes. Evidence: absent.
5. **In-house prior.** Finding (3): Kalman/IMM/Markov-switching/BOCPD gave no sizing or gating lead, and price-derived slope gates hurt a reversion book. A "rising/stable" eigenvalue gate is a slope gate in a different basis and should be expected to inherit that harm. Note that a long-only reversion book buying dips wants the opposite of trend confirmation.

## 4. Practical pitfalls (checklist for any test)

- **Dictionary choice / overfitting.** Dictionary size d versus window N: keep N/d^2 large. Cross terms grow quadratically. Overfit is the default outcome; report in-sample vs held-out one-step R^2 per observable (expect about zero for returns).
- **Rank truncation.** SVD truncation with the Gavish and Donoho (2014), IEEE Trans. Inf. Theory, optimal hard threshold [RECALL], peer-reviewed, assumes i.i.d. noise of known/estimable scale. It is a defensible no-tuning choice. With near-white returns it will often keep very few modes, which is informative in itself.
- **Regularisation.** Ridge/Tikhonov EDMD stabilises the pseudoinverse but biases eigenvalues toward zero, which mechanically produces "decaying" regimes. Compare against a fixed ridge, and re-check the gate's information content after removing this shrinkage artefact.
- **Noise-bias fixes.** Total-least-squares DMD (Hemati et al. 2017, Dawson et al. 2016) and forward-backward DMD [RECALL] reduce eigenvalue damping bias. They need accurate rank selection and still assume additive observation noise, whereas crypto noise is mostly innovation noise in the returns themselves.
- **Spurious eigenvalues** in EDMD with rich or redundant dictionaries (Colbrook and Townsend, "Rigorous data-driven computation of spectral properties of Koopman operators", CPAM 2024, [RECALL], peer-reviewed; residual-DMD checks) [RECALL]. Use residual-based filtering of eigenpairs if any are used.
- **Non-stationarity / window length.** The window must be long enough for stable estimates but short enough for regime change. This tension is not resolved in the DMD literature for finance. Choose the window by a pre-registered grid with one nested-validation pick, not by in-sample P&L (Mann and Kutz's window learning step is a warning here).
- **Look-ahead.** K fitted from pairs (t, t+1) must use pairs fully inside the window ending at bar t, so the last pair uses x_t from the bar before t. The Z2 snapshot at the window end must be closed. Our walk-forward lesson applies: purge the training window >= 48 bars before test start. All observables must be causal (no centred MAs).
- **Multi-step projection K^k.** Powers of an estimated K amplify its errors, and for k near 96 the projection reduces to the dominant eigenmode. Finding (1) says 1-96 bar direction forecasts never beat costs for any model tried, so K^k psi(x) should be expected to fail the same screen.

## 5. Online / incremental DMD

- **Zhang, Rowley, Deem, Cattafesta (2019)**, "Online dynamic mode decomposition for time-varying systems", SIAM J. Applied Dynamical Systems 18(3); arXiv 1707.02876. [OPENED abstract]. Grade: peer-reviewed (journal venue from recall; arXiv page confirmed title and authors). Exact DMD matrix via rank-1 updates without storing history, a forgetting weight, and a windowed variant. The authors report it is most efficient when state dimension is below about 200. A 15 m bot with d about 20-40 observables fits easily. Cost is trivial relative to compute budget.
- Equivalent: recursive least squares with a forgetting factor (classical adaptive filtering, [RECALL], textbook, e.g. Haykin). Online DMD is RLS on the lifted state. If the study proceeds, an exponentially weighted RLS VAR(1) is the simplest implementation and is the proper control for "does Koopman add anything".
- Caveat: online updates solve compute, not the statistical noise issue in section 3. Also a forgetting factor on numerically near-singular covariances needs regularisation.

## 6. Brief verdicts

| Item | Verdict | Reason |
|---|---|---|
| Neural ODEs for regularly sampled 15 m bars | Not recommended. | Chen et al. 2018 (NeurIPS, [RECALL], peer-reviewed) target irregular sampling and continuous-time latents. For regular bars a discrete RNN/SSM is equivalent and we have LSTM/GRU/Mamba variants. A continuous-time prior adds no information; our finding that an unlearnable target is a data problem applies. I know of no verified after-cost evidence. |
| PINNs for spot price series | Not applicable. | A PINN needs a governing PDE residual. Spot price has no physical law; Black-Scholes-type PDEs apply to derivative pricing, not to forecasting an underlying spot. Raissi et al. 2019 (J. Comput. Phys., [RECALL], peer-reviewed). No trading evidence known. |
| Lyapunov / stochastic Lyapunov (Khasminskii) / control barrier functions | Not a signal; at most a risk-constraint framework. | Stochastic Lyapunov criteria (Khasminskii, "Stochastic Stability of Differential Equations", book, [RECALL]) prove stability of a specified SDE, so they need a model that we do not have. Finite-time Lyapunov exponent estimates from price series are notoriously unreliable on short noisy samples. Control barrier functions (Ames et al. 2017, IEEE TAC, [RECALL], peer-reviewed) enforce safety sets on known dynamics. As a drawdown/position cap they reduce to simple limits already available (stoploss, stake caps). I know of no verified trading evidence. |

## 7. Implications for our study (ranked)

Ordered by expected benefit / cost, assuming a screen-first discipline (S1 signal check before any backtest).

1. **Spectral/persistence features of the squared-return observable as a sizer/gate feature (screen only).** The only item with a plausible link to our one weak lead (vol burst at entry). Test the rolling decay rate or mode amplitude of |r| or r^2 as a predictor of the dip-buy label's outcome (paired AUC on the existing width-book trades, both halves). Must beat: atr_pct_roll, rolling 96-bar realised vol, dymi_period < 14 flag, GARCH(1,1) persistence. Pass requires incremental AUC conditional on those, not marginal AUC. Cost: low (online RLS on a small d).
2. **Direct baseline comparison: Koopman K versus a plain ridge VAR(1) on the same observables, versus AR(p), versus persistence.** If K^1 with the nonlinear dictionary does not beat a ridge VAR(1) on held-out one-step observable R^2, stop. Expect near-zero for return observables (finding 1 and 2).
3. **Eigenvalue regime gate (user's proposal (b)).** Treat as a gate screen on the dip-buy entries. Must beat: lag-1/lag-k return autocorrelation, variance ratio (Lo and MacKinlay 1988), Hurst/DFA exponent, realised vol, plus the earlier Kalman/BOCPD gates which all failed. Because price-slope gates hurt a reversion book, a priori expectation is no benefit or harm. Use a real-valued summary only (spectral radius or leading-mode decay), not the imaginary sign. Ask the gate to be tested in both halves and at an operating point.
4. **Direction forecast K^k psi (proposal (a)).** Lowest priority. Finding (1) says the forecasting-direction family fails costs for k up to 96. Include only as a single cheap control row, with random-eigenvector surrogate and shuffled-time K as nulls (liveness check: a null arm must reproduce the control byte for byte).
5. **HAVOK forcing term as a burst predictor.** Optional, only if item 1 passes. Baseline: simple rolling kurtosis and realised-vol-of-vol.

**Required nulls for every Koopman quantity:** (i) the same pipeline on time-shuffled or phase-randomised returns (the surrogate spectrum should be uninformative), (ii) block-bootstrapped confidence intervals on eigenvalue estimates at the chosen window, to show the signal exceeds estimation noise, (iii) a check that the quantity is not just a proxy for realised vol (partial correlation with atr_pct_roll, per our 'return proxy' finding in 045).

**Claims in the user's source text that are unsupported or ill-posed**
- "|lambda| < 1 decaying, = 1 random walk, > 1 explosive" as a regime taxonomy: valid only for the true Koopman spectrum of a well-specified linear system. On standardized stationary observables |lambda| >= 1 is estimation error or a unit-root dictionary element. A random walk corresponds to a unit root in the price-level observable, not in the return.
- "Dominant eigenvalue >= 1 with positive imaginary part signals a stable upward trend": unsupported. Imaginary parts come in conjugate pairs, so their sign carries no direction. Upward versus downward is decided by eigenvector projection, not eigenvalue. "Stable" and ">= 1" also contradict each other.
- "Complex = rotation" as a cycle detector: a rotation frequency estimated from a short noisy window is not distinguishable from noise without a significance test. No verified evidence of exploitable cycles in crypto 15 m bars.
- "Koopman linearises the nonlinear market" implicitly asserts a low-dimensional invariant subspace in the dictionary. For near-martingale returns, nothing in the literature I opened or recall supports this.

## References

| # | Citation | Grade | Status |
|---|---|---|---|
| 1 | Mann J., Kutz J.N. (2016) Dynamic mode decomposition for financial trading strategies. Quantitative Finance 16(11):1643-1655. https://arxiv.org/abs/1508.04487 | peer-reviewed | OPENED (abstract; PDF unparseable) |
| 2 | Cui L., Long W. (2016) Trading strategy based on dynamic mode decomposition: tested in Chinese stock market. Physica A 461:498-508. https://ideas.repec.org/a/eee/phsmap/v461y2016icp498-508.html | peer-reviewed | SEARCH snippet only |
| 3 | Brunton S.L., Brunton B.W., Proctor J.L., Kaiser E., Kutz J.N. (2017) Chaos as an intermittently forced linear system. Nature Communications. https://arxiv.org/abs/1608.05306 | peer-reviewed | OPENED (abstract) |
| 4 | Zhang H., Rowley C.W., Deem E.A., Cattafesta L.N. (2019) Online dynamic mode decomposition for time-varying systems. SIAM J. Appl. Dyn. Syst. https://arxiv.org/abs/1707.02876 | peer-reviewed (venue from recall) | OPENED (abstract) |
| 5 | Williams M.O., Kevrekidis I.G., Rowley C.W. (2015) A data-driven approximation of the Koopman operator: extending DMD. J. Nonlinear Sci. | peer-reviewed | RECALL |
| 6 | Korda M., Mezic I. (2018) On convergence of extended dynamic mode decomposition to the Koopman operator. J. Nonlinear Sci. | peer-reviewed | RECALL |
| 7 | Dawson S.T.M. et al. (2016) Characterizing and correcting for the effect of sensor noise in the DMD. Exp. Fluids; Hemati M.S. et al. (2017) De-biasing the DMD for applications in noisy environments. Theor. Comput. Fluid Dyn. | peer-reviewed | RECALL |
| 8 | Gavish M., Donoho D.L. (2014) The optimal hard threshold for singular values is 4/sqrt(3). IEEE Trans. Inf. Theory. | peer-reviewed | RECALL |
| 9 | Colbrook M.J., Townsend A. (2024) Rigorous data-driven computation of spectral properties of Koopman operators. Comm. Pure Appl. Math. | peer-reviewed | RECALL |
| 10 | Chen R.T.Q. et al. (2018) Neural ordinary differential equations. NeurIPS. | peer-reviewed | RECALL |
| 11 | Raissi M., Perdikaris P., Karniadakis G.E. (2019) Physics-informed neural networks. J. Comput. Phys. | peer-reviewed | RECALL |
| 12 | Khasminskii R. Stochastic Stability of Differential Equations. | book | RECALL |
| 13 | Ames A.D. et al. (2017) Control barrier function based quadratic programs for safety critical systems. IEEE TAC. | peer-reviewed | RECALL |
| 14 | Lo A.W., MacKinlay A.C. (1988) Stock market prices do not follow random walks. Rev. Financial Studies. | peer-reviewed | RECALL |
| 15 | Patyn/Deconinck, concise introduction to Koopman theory and EDMD, https://arxiv.org/pdf/2410.02766 | preprint | SEARCH snippet only |

Caveat on this review: I opened four abstract pages in total and read no full paper text. Everything in sections 2-4 beyond the abstracts is from memory of standard results. Two arXiv IDs I first tried from memory were wrong and returned unrelated papers; the IDs above were then confirmed via the abstract pages. Treat unchecked RECALL items (year, venue) as needing verification before they go into any write-up.
