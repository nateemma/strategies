# 049 Non-linear / noisy-state filtering: literature review

Scope: crypto spot, long-only, 15 m bars, mean-reversion (gbb) entries, ~30 bp round trip. Classifier/sizer study only.

Evidence-grade key: **[P]** peer-reviewed, **[W]** working paper or preprint, **[B]** book or practitioner white paper, **[A]** anecdotal or blog. Only Adams-MacKay [R12] and Cederburg et al. [R9] were opened in this session. The other citations come from my recall of the literature and were not re-fetched. I am confident of the author, title and venue for each, but verify page numbers and URLs before quoting. Where I found no study, I say so rather than infer one.

## 1. Kalman filter vs EMA/Holt for trend and crossovers

**Equivalences (settled theory).**
- A steady-state local-level Kalman filter is an exponentially weighted moving average. The gain is set by the signal-to-noise ratio q = σ²_level/σ²_obs. Muth showed in 1960 that exponential smoothing is optimal for a random walk plus noise [R1]. Harvey's structural time-series text gives the full state-space treatment [R2].
- The local linear trend model reduces at steady state to Holt's double exponential smoothing, with the two smoothing constants fixed by the level and slope noise variances [R2]. Hyndman et al. formalise this as ETS state-space models [R3].
- So a "Kalman trend" with fixed q is Holt/EMA with a different parameterisation. Any gain must come from something the EMA lacks:
  - time-varying gain (adaptive q or R),
  - an innovation-based uncertainty estimate,
  - a richer state (cycle, seasonal, regressors).

**Trading evidence.**
- The most careful comparison I know is Bruder, Dao, Richard and Roncalli [R4]. They compare moving averages, Kalman filters and L1 trend filters for momentum signals. Their conclusion is that the filters differ mainly in lag versus smoothness, and that choosing the filter parameter matters more than the filter family. This is a white paper [B]. I did not re-verify the specific numbers, so I do not quote any.
- I found no peer-reviewed study showing that a Kalman trend filter beats a tuned EMA or Holt after costs out of sample. QuantConnect-forum Kalman-crossover posts for crypto exist [A] [R5]. They are in-sample and lack cost and multiple-testing control.
- Moving-average rules do have some peer-reviewed support in equities [R6], but this is not Kalman-specific.
- The claim that the filter "anticipates" crossovers is not supported. A causal filter cannot lead its input. At best it has less lag at the same noise level, and the frontier trades one against the other, as in any causal smoother. Your finding that Holt, AR and Theta never beat 30 bp is the expected result.

## 2. Kalman slope with uncertainty as a regime or trend filter

- Time-series momentum is the trend-following evidence base in futures [R7]. Its signal is the sign of past return, which is already a crude slope. I found no strong study showing that a Kalman slope z-score (slope divided by its posterior standard deviation) improves on a plain lookback sign after costs.
- The idea is plausible: gate on |slope|/σ_slope instead of slope alone. It is a signal-to-noise t-statistic on trend, close to a rolling regression t-stat. The evidence for it is theoretical or anecdotal [A], not demonstrated.
- Crypto-specific Kalman trend gating: I found no rigorous paper. Treat any Sharpe figures in blog posts as unreliable.

## 3. Regime switching: Markov-switching, HMM, IMM

**Foundations.**
- Hamilton's 1989 Markov-switching model [R8a] and Kim's smoother [R8b] are the canonical references.
- Ang and Bekaert [R8c] showed regime-switching asset allocation can be valuable in-sample and in some out-of-sample tests, mostly via the volatility regime.
- Nystrup, Madsen and Lindström [R8d] report HMM-based dynamic allocation with modest out-of-sample benefit. The gain comes mostly from reduced risk in high-volatility states, not higher returns.
- Nystrup et al. also document the main instability problem: HMM states flip rapidly and parameters are unstable unless persistence is penalised [R8e].

**Crypto.**
- Koki, Leonardos and Piliouras [R8f] fit Bayesian HMMs to crypto returns and report mixed predictability. Regime structure is clear, return forecasting is weak.
- The recent crypto HMM literature I surfaced is largely preprints [W] and blog posts [A]. One 2026 preprint reports that regime-aware modelling "captures transitions between low-volatility consolidation and high-volatility turbulent phases" [R8g]. That is a description of regimes, not an after-cost out-of-sample result.
- I found no robust peer-reviewed evidence that an HMM avoids a crypto bear market long-only after costs.

**IMM.**
- Interacting Multiple Model filters come from target tracking (Bar-Shalom) [R10]. Applications to finance are sparse. I found no credible out-of-sample trading evidence, so treat IMM as untested here.

**Pitfalls (well documented).**
1. Smoothed probabilities use future data. Use filtered probabilities only [R8b]. This is the most common look-ahead bug in blog backtests.
2. Regime labels lag at turns by construction. Bear-market detection typically fires after a large part of the drawdown.
3. Parameter instability and label switching make walk-forward refitting necessary [R8e].
4. Most of the usable signal is "volatility is high", which a plain volatility rule captures more cheaply. The gain over a simple volatility gate should be tested explicitly.

## 4. Bayesian online changepoint detection (BOCPD)

- Adams and MacKay [R12] derive an exact online run-length posterior with a hazard function and conjugate predictive models. It is causal by design, which is its attraction here.
- van den Burg and Williams [R13] benchmark many changepoint methods, BOCPD included, on real series. BOCPD is competitive but sensitive to hyperparameters (hazard, prior) and to model misspecification [W].
- Financial returns are fat-tailed and heteroskedastic. Under a Gaussian predictive model, volatility spikes are read as changepoints, so BOCPD becomes a noisy volatility-change detector. Student-t predictives mitigate this (see section 9).
- I found no peer-reviewed study showing that BOCPD improves after-cost exits or regime gating on crypto. Use as a feature to be screened, not a presumed gain.

## 5. Innovation-based features and volatility-managed sizing

**Innovations.**
- The normalised innovation squared (NIS) is chi-squared distributed under a correct filter. It is a standard consistency and fault-detection statistic [R10]. Adaptive covariance estimation from innovations dates to Mehra [R11].
- As a feature, NIS is a standardised surprise: the one-step error divided by the predicted standard deviation. Consider it a close relative of a return z-score or the DYMI burst flag. I found no finance paper showing it adds information beyond realised-volatility features. This is untested rather than refuted.
- The filter's estimated q (signal-to-noise) is a derived slow variable. It will correlate with trendiness and realised variance, so check correlation with your existing atr_pct_roll before treating it as new information.

**Volatility-managed sizing.**
- Moreira and Muir [R14] report that scaling factor exposure by the inverse of lagged realised variance raises alpha and Sharpe in-sample [P].
- Cederburg, O'Doherty, Wang and Yan [R9] test 103 strategies. Volatility-managed versions do not systematically beat unmanaged ones in real-time out-of-sample comparisons, because the spanning-regression results rely on unstable estimates [P]. The benefit is more reliable for momentum, profitability and betting-against-beta, and small elsewhere.
- Barroso and Santa-Clara [R15] and Daniel and Moskowitz [R16] show volatility scaling mitigates momentum crashes [P]. Harvey et al. [R17] find volatility targeting improves Sharpe for risk assets with leverage-like behaviour and does little for bonds and currencies [W].
- Implication: sizing on a volatility signal has legitimate support when the signal predicts the payoff of the specific strategy. Your finding that a DYMI burst flag splits the width book is a strategy-specific conditioning of this kind. The critiques say to test it out of sample with a pre-registered rule, which you already do.

## 6. Time-varying beta and dynamic hedge ratios

- Elliott, van der Hoek and Malcolm [R18] model the spread as a mean-reverting state-space process. Chan's practitioner text [R19] popularised Kalman hedge ratios for pairs.
- For crypto I found no peer-reviewed paper with out-of-sample Kalman hedge-ratio results. A Medium write-up reports positive Sharpe on some pairs that rarely exceeds 1 [A] [R20]. A 2026 Frontiers paper argues Kalman approaches suffer from linearity and stationarity assumptions, estimation error and parameter instability [W] [R21].
- Relevance to you: a long-only alt book cannot hedge, so a time-varying beta against BTC is useful as a feature (alt-vs-market residual momentum or relative weakness) rather than a hedge. This matches your TODO on relative weakness. Evidence for it in crypto is weak.
- Dynamic regression does not imply cointegration. A drifting beta can mask a non-stationary spread [R19].

## 7. UKF / EKF / particle / ensemble filters

- Particle filters genuinely help where the state-space model is non-linear and non-Gaussian, chiefly stochastic volatility. The bootstrap filter is Gordon, Salmond and Smith [R22]. Stochastic-volatility particle filtering has solid peer-reviewed support (Pitt and Shephard auxiliary PF) [R23].
- The UKF improves on the EKF for strongly non-linear measurement maps [R24], but only if the non-linear model is correct.
- For a price trend model that is already linear-Gaussian, the UKF, EKF and ensemble KF collapse to the linear KF or add only sampling noise. I found no credible after-cost trading result for UKF or EKF on prices. The honest conclusion is that non-linear filters pay off for latent volatility, not for latent trend.

## 8. Deep state-space models

- S4 [R25], Mamba [R26] and DeepAR [R27] have strong benchmark results on sequence and forecasting tasks. Deep State Space Models for forecasting are in [R28].
- Financial applications such as MambaStock [R29] report forecasting-error metrics [W]. I found no credible after-cost out-of-sample trading evidence.
- Zeng et al. [R30] show that simple linear models often match transformer forecasters on standard benchmarks [P]. Combined with your own finding that the data (not the model) is the ceiling, deep SSMs on the same inputs are unlikely to help. Your repo already has Mamba/Mamba2/TSMamba, so this is not a new direction.

## 9. Robust and heavy-tailed Kalman filters

- Roth, Özkan and Gustafsson [R31] give a Student-t filter for heavy-tailed process and measurement noise. Huang et al. [R32] give a robust Student-t Kalman filter with variational Bayes. Huber-type M-estimation filters are standard in robust control [R10].
- These make the filter downweight outlier observations instead of chasing them. This is relevant to crypto wicks and bad prints.
- No finance paper I found shows an after-cost improvement. The mechanism is sound and cheap to test, but the benefit is robustness of the estimate, not alpha.
- Caveat for a mean-reversion book: your entries are outliers (below the lower band). A robust filter that rejects outliers will by design deny the very surprise your strategy trades. The innovation then becomes the informative output, not the state.

## 10. Practical notes

- **Causal vs smoothed.** The RTS smoother uses future observations [R2]. Use `filter` outputs only. Never use `smooth`, in features or in labels used as inputs.
- **Parameter estimation.** Fit MLE or EM on training data only, then freeze, or refit walk-forward with a purge (you already purge 48 bars). Refit on the test window leaks the future. The Harvey text [R2] and statsmodels docs [R33] describe MLE of state-space models.
- **Online APIs.** statsmodels `UnobservedComponents` / `MLEResults.extend` and `append` support online filtering without refitting [R33]. pykalman has `filter_update` [R34]. filterpy provides step-wise predict/update [R35]. I did not benchmark these.
- **Numerical stability.** Use the Joseph-form covariance update and symmetrise P. Square-root and UD filters are more stable for ill-conditioned problems [R10]. For a 2-state local linear trend this is a minor concern.
- **Selection bias.** Tuning q and R over many assets and horizons inflates results. Apply the deflated Sharpe logic of Bailey and Lopez de Prado [R36] to any grid you run.

## Implications for our study (ranked)

**(a) Stake sizing.**
1. Volatility-conditioned sizing has the best literature support: Barroso and Santa-Clara [R15] and Daniel and Moskowitz [R16]. Cederburg et al. [R9] warn that the benefit is strategy-specific and fragile out of sample. Your DYMI flag fits this pattern and is the strongest lead. Keep the pre-registered, capital-neutral design.
2. NIS or innovation z-score as a sizing feature: plausible and untested. Screen first for correlation with DYMI and atr_pct_roll. If rho is high, it is redundant, per your own lesson on correlated factors.
3. Kalman-estimated signal-to-noise ratio: weak evidence, likely collinear with realised volatility.

**(b) Entry gating and bear-regime avoidance.**
1. Filtered (never smoothed) HMM or Markov-switching probabilities have the most literature [R8a-R8e]. The reliable part is volatility-state detection, so benchmark against a plain realised-volatility or drawdown gate. Expect lag at turns and no guarantee on a 2022-type slide.
2. Kalman slope-over-uncertainty trend gate: plausible, no direct evidence. It is a smoothed version of your 038 Holt trend-state idea, so test it as a variant of that plan rather than as a new family.
3. BOCPD with a Student-t predictive: usable as a causal break feature, no trading evidence. Gaussian BOCPD mostly detects volatility jumps.

**(c) Exits.** No evidence found for any filter-based exit improving after costs. Innovation-based or changepoint exits are untested. Your own exit studies (take-profit ATR, grace) have stronger in-house support than anything here.

**(d) Crossing and whipsaw reduction.** Theory says a steady-state Kalman filter equals an EMA and a local linear trend equals Holt [R1-R3]. Reduced whipsaw comes from smoother filtering (higher lag), not from a free lunch. Bruder et al. [R4] frame it as a lag-versus-noise trade-off. Adaptive-gain filters can change the trade-off dynamically, but I found no peer-reviewed after-cost proof.

**Unsupported popular claims.**
- "Kalman filters anticipate MACD crossovers." A causal filter cannot lead its input. It can only lag less at the cost of more noise.
- "Kalman filters eliminate false crossovers." They trade false crossovers for delay. No cited study shows net elimination after costs.
- "Kalman hedge ratios produce Sharpe above 1 in crypto pairs." Only anecdotal posts [R20], and the one I found reports rarely above 1.
- "HMM regime strategies avoid bear markets." Blog backtests commonly use smoothed probabilities. This is look-ahead.
- "Deep state-space models beat classical filters on trading." Reported gains are forecast-error metrics, not after-cost results.

Overall verdict: the literature does not support a Kalman or state-space method adding after-cost alpha on 15 m price direction. Its credible role here is as a source of causal standardised features (innovation z-score, slope uncertainty, filtered regime probability). Those are candidates for the sizing and gating screens, and they must be tested against the volatility baselines you already have.

## References

- [R1] Muth, J. F. (1960). Optimal properties of exponentially weighted forecasts. JASA 55. [P]
- [R2] Harvey, A. C. (1989). Forecasting, Structural Time Series Models and the Kalman Filter. Cambridge UP. [B]
- [R3] Hyndman, Koehler, Ord, Snyder (2008). Forecasting with Exponential Smoothing: The State Space Approach. Springer. [B]
- [R4] Bruder, Dao, Richard, Roncalli (2011). Trend Filtering Methods for Momentum Strategies. Lyxor white paper, SSRN. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2289097 [B]
- [R5] QuantConnect forum, "Share: Kalman filter crossovers for crypto". https://www.quantconnect.com/forum/discussion/12768/share-kalman-filter-crossovers-for-crypto-and-smart-rollingwindows/ [A]
- [R6] Brock, Lakonishok, LeBaron (1992). Simple technical trading rules and the stochastic properties of stock returns. Journal of Finance 47. [P]
- [R7] Moskowitz, Ooi, Pedersen (2012). Time series momentum. Journal of Financial Economics 104. [P]
- [R8a] Hamilton (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. Econometrica 57. [P]
- [R8b] Kim (1994). Dynamic linear models with Markov-switching. Journal of Econometrics 60. [P]
- [R8c] Ang, Bekaert (2002). International asset allocation with regime shifts. Review of Financial Studies 15. [P]
- [R8d] Nystrup, Madsen, Lindström (2015/2017). Regime-based versus static asset allocation; Long memory of financial time series and HMMs with time-varying parameters. [P/W]
- [R8e] Nystrup, Kolm, Lindström (2020). Learning hidden Markov models with persistent states by penalising jumps. Expert Systems with Applications. [P]
- [R8f] Koki, Leonardos, Piliouras (2022). Exploring the predictability of cryptocurrencies via Bayesian hidden Markov models. Research in International Business and Finance. [P]
- [R8g] Regime-aware crypto modelling preprint (2026). https://www.preprints.org/manuscript/202603.0831 [W]
- [R9] Cederburg, O'Doherty, Wang, Yan (2020). On the performance of volatility-managed portfolios. Journal of Financial Economics 138(1), 95-117. https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117 [P]
- [R10] Bar-Shalom, Li, Kirubarajan (2001). Estimation with Applications to Tracking and Navigation. Wiley. [B]
- [R11] Mehra (1970). On the identification of variances and adaptive Kalman filtering. IEEE Trans. Automatic Control 15. [P]
- [R12] Adams, MacKay (2007). Bayesian Online Changepoint Detection. https://arxiv.org/abs/0710.3742 [W]
- [R13] van den Burg, Williams (2020). An evaluation of change point detection algorithms. https://arxiv.org/abs/2003.06222 [W]
- [R14] Moreira, Muir (2017). Volatility-managed portfolios. Journal of Finance 72. [P]
- [R15] Barroso, Santa-Clara (2015). Momentum has its moments. Journal of Financial Economics 116. [P]
- [R16] Daniel, Moskowitz (2016). Momentum crashes. Journal of Financial Economics 122. [P]
- [R17] Harvey, Hoyle, Korgaonkar, Rattray, Sargaison, Van Hemert (2018). The impact of volatility targeting. SSRN. [W]
- [R18] Elliott, van der Hoek, Malcolm (2005). Pairs trading. Quantitative Finance 5. [P]
- [R19] Chan (2013). Algorithmic Trading: Winning Strategies and Their Rationale. Wiley. [B]
- [R20] "Exploring Statistical Arbitrage in Cryptocurrency", Medium. https://medium.com/analytics-vidhya/exploring-statistical-arbitrage-in-cryptocurrency-924ad6bf2a57 [A]
- [R21] Frontiers in Applied Mathematics and Statistics (2026), article 1749337. https://public-pages-files-2025.frontiersin.org/journals/applied-mathematics-and-statistics/articles/10.3389/fams.2026.1749337/pdf [W]
- [R22] Gordon, Salmond, Smith (1993). Novel approach to nonlinear/non-Gaussian Bayesian state estimation. IEE Proc. F. [P]
- [R23] Pitt, Shephard (1999). Filtering via simulation: auxiliary particle filters. JASA 94. [P]
- [R24] Julier, Uhlmann (2004). Unscented filtering and nonlinear estimation. Proc. IEEE 92. [P]
- [R25] Gu, Goel, Re (2022). Efficiently modeling long sequences with structured state spaces (S4). https://arxiv.org/abs/2111.00396 [W]
- [R26] Gu, Dao (2023). Mamba: linear-time sequence modeling with selective state spaces. https://arxiv.org/abs/2312.00752 [W]
- [R27] Salinas et al. (2017/2020). DeepAR. https://arxiv.org/abs/1704.04110 [P]
- [R28] Rangapuram et al. (2018). Deep state space models for time series forecasting. NeurIPS. [P]
- [R29] MambaStock (2024). https://arxiv.org/abs/2402.18959 [W]
- [R30] Zeng et al. (2023). Are transformers effective for time series forecasting? https://arxiv.org/abs/2205.13504 [P]
- [R31] Roth, Özkan, Gustafsson (2013). A Student's t filter for heavy tailed process and measurement noise. ICASSP. [P]
- [R32] Huang, Zhang, Li, Chambers (2017). A novel robust Student's t-based Kalman filter. IEEE Trans. Aerospace and Electronic Systems 53. [P]
- [R33] statsmodels state-space documentation. https://www.statsmodels.org/stable/statespace.html [B]
- [R34] pykalman documentation. https://pykalman.github.io/ [B]
- [R35] filterpy repository. https://github.com/rlabbe/filterpy [B]
- [R36] Bailey, Lopez de Prado (2014). The deflated Sharpe ratio. Journal of Portfolio Management 40. [P]
