# Anomaly-score architectures for short crypto windows: ranked review

Scope: 32-64 bar windows of 15-minute candles, 20-40 engineered features, about 10 pairs, about 800K rows. The existing model is GANomaly (encoder-decoder-encoder with a GAN phase) plus an MLP head. The question is whether an anomaly score adds information as one extra feature or sizer input. Judge it on walk-forward trading results, not detection benchmarks.

Caveat: this review is written from the primary papers' abstracts and well-known results. I quote no benchmark numbers, because none are needed for the ranking. I did not find or verify any crypto-specific study showing that a deep anomaly score helps. Treat finance evidence as absent, not negative. The links were written from memory of the canonical arXiv, ACM and PMLR pages and were not re-checked online when this was written (2026-12-21).

## Critiques that frame everything

- **Wu and Keogh**: common TSAD benchmarks (Yahoo, NASA, Numenta, Mars Science Lab) suffer from triviality, unrealistic anomaly density, mislabeled ground truth and run-to-failure bias. Many problems are solved by a one-line detector. https://arxiv.org/abs/2009.13807
- **Kim et al., AAAI 2022**: point-adjust (PA) evaluation inflates F1, and a random score can look state of the art under PA. https://arxiv.org/abs/2109.05257
- **Sarfraz et al., ICML 2024 position paper**: reports that recent deep TSAD methods, Anomaly Transformer among them, often fail to beat simple baselines under fair protocols. It argues for stricter evaluation. https://arxiv.org/abs/2405.02678
- **Schmidl et al., VLDB 2022**: a large comparison of 71 algorithms found no clear deep-learning advantage, and the simple methods were competitive. https://dl.acm.org/doi/10.14778/3538598.3538602

Implication here: published TSAD rankings are weak evidence. Even in their own setting, the deep methods have not clearly beaten the simple ones. Our label (a rare Buy/Sell bar) is also not an "anomaly" in the benchmark sense.

## Ranked candidates (benefit divided by cost, for this setting)

### 1. Non-deep baselines (build first, near-zero cost)
Robust z-score or Mahalanobis distance on the engineered features (use a shrinkage covariance), kNN distance to a training-fold reference set, and Isolation Forest (Liu et al., ICDM 2008, https://doi.org/10.1109/ICDM.2008.17). Matrix-profile (Yeh et al., ICDM 2016, https://www.cs.ucr.edu/~eamonn/MatrixProfile.html) gives subsequence nearest-neighbour distance. It is the one non-deep baseline that treats the window as a sequence.
- Stability: deterministic, or very stable.
- Sequences: Mahalanobis, kNN and Isolation Forest see a flat vector (use window-summary features or the last bar plus a few lags). Matrix-profile sees the window natively.
- Compute: CPU, seconds to minutes (kNN with a KD-tree or approximate search at 800K rows). Matrix-profile is heavier but feasible per pair.
- Evidence: strong as baselines, per Wu & Keogh and Schmidl.
- Fit: best. They test the "does an anomaly score carry any information" question for almost no cost. Fit on the training fold only, and refit per fold.

### 2. Plain conv or patch autoencoder (reconstruction error)
A 1D-conv or patch-MLP autoencoder over the whole window, with the per-window reconstruction error (and optionally per-feature error) as the score. It uses the same loss as the existing GANomaly generator, but without the adversarial part and the latent re-encoder.
- Stability: high (single MSE objective, no GAN).
- Sequences: convolution or patches over time. This fixes the "flatten" and "last LSTM step" problems.
- Compute: small, under 1M parameters, trains in minutes on MLX.
- Evidence: a standard baseline in every TSAD survey. It is often as good as fancier methods.
- Fit: very high. It is the cleanest isolation of what the existing model lacks. Add a Huber or robust loss, and train mostly on Hold bars.
- Cost in MLX: low.

### 3. Deep SAD / Deep SVDD on the same encoder
Deep SVDD (Ruff et al., ICML 2018, https://proceedings.mlr.press/v80/ruff18a.html) maps data into a small hypersphere around a centre c, and the score is the distance to c. Deep SAD (Ruff et al., ICLR 2020, https://arxiv.org/abs/1906.02694) adds a few labelled anomalies and pushes them away from c. Here the labelled anomalies would be the 1-2% Buy/Sell bars.
- Stability: moderate. It needs a bias-free network and a fixed centre to avoid hypersphere collapse. There is no GAN.
- Sequences: whatever encoder you attach (conv or patch encoder).
- Compute: small.
- Evidence: good on images and tabular data, thin on time series.
- Fit: the only candidate that uses the labels directly, so it answers "does the score separate signal bars". The risk is that it becomes a classifier in disguise, which makes it redundant with the existing MLP head. Check the correlation with the existing head's output first. Use a prior-cap on labelled-anomaly weight, since the label ratio is 1-2%.
- Cost in MLX: low. It is an encoder, a fixed centre and a distance loss.

### 4. USAD
Two autoencoders sharing one encoder and trained adversarially in two phases (Audibert et al., KDD 2020, https://doi.org/10.1145/3394486.3403392). It is built to be more stable than GAN-style training. Score = a weighted sum of both reconstruction errors.
- Stability: better than GANomaly by design, but still adversarial.
- Sequences: the original flattens the window into an MLP. A conv encoder can be swapped in.
- Compute: small.
- Evidence: moderate. Published on server and industrial data, and re-checked in the critiques above.
- Fit: medium. It is a plausible "fix GANomaly" step, but it adds adversarial complexity over candidate 2 with unproven benefit.
- Cost in MLX: low-medium.

### 5. PatchTST / TimesNet as scorers (reconstruction or forecast error)
PatchTST (Nie et al., ICLR 2023, https://arxiv.org/abs/2211.14730) uses patching and channel independence. TimesNet (Wu et al., ICLR 2023, https://arxiv.org/abs/2210.02186) folds 1D series into 2D by detected periods, and it reports anomaly-detection results.
- Stability: good, standard supervised-style training.
- Sequences: native.
- Compute: medium. PatchTST is cheap. TimesNet's FFT period folding and 2D convs are heavier, and 15-minute crypto has weak periodicity beyond the daily cycle.
- Evidence: strong on forecasting benchmarks, weaker for anomaly detection. A forecasting-error score inherits the project's finding that forward returns are not predictable from these inputs, so the error may just track volatility.
- Fit: low-medium. A patch encoder inside candidate 2 gets most of the benefit. Avoid a full forecaster.

### 6. TranAD
Transformer encoder-decoder with a two-phase, focus-score self-conditioning scheme and adversarial training (Tuli et al., VLDB 2022, https://arxiv.org/abs/2201.07284).
- Stability: moderate, includes an adversarial phase.
- Sequences: attention over the window.
- Compute: medium, small for 64 bars.
- Evidence: moderate. Gains on its own benchmarks are subject to the PA critique.
- Fit: low-medium. More machinery than the problem justifies before simpler scorers are shown to work.

### 7. Normalizing flows (GANF)
Graph-augmented flow that models the density of multiple series, with a learned graph across series (Dai and Chen, ICLR 2022, https://arxiv.org/abs/2202.07857). The score is negative log-likelihood.
- Stability: flows can be numerically fragile (log-determinants, exploding densities), which matches the NaN history. Needs gradient clipping and careful normalisation.
- Sequences: RNN or graph conditioning.
- Compute: medium-high. The graph is over entities (sensors, or pairs). Here the 20-40 features are not separable entities, so the graph part adds little. A simple conditional flow on the window summary is the realistic version.
- Evidence: moderate, on water-treatment and traffic data.
- Fit: low. Density estimation in 20-40 dimensions on heavy-tailed financial features is hard. The Mahalanobis and kNN baselines are a cheap proxy for density.

### 8. Anomaly Transformer (association discrepancy)
Compares each point's learned attention distribution with a Gaussian prior, with a minimax training scheme (Xu et al., ICLR 2022, https://arxiv.org/abs/2110.02642).
- Stability: the minimax training is fiddly.
- Sequences: attention over the window.
- Compute: medium.
- Evidence: the headline numbers rely on point-adjust, and later critiques (Kim et al., Sarfraz et al.) show that the gains largely vanish under fair evaluation.
- Fit: lowest. The method is designed for point anomalies in long series with contiguous anomaly segments. Our windows are short and our targets are rare single bars.

## Finance and crypto
I did not find a trustworthy crypto-bar study showing that a deep anomaly score improves a downstream classifier or a sizer. Do not rely on published detection numbers. The in-repo walk-forward screen is the only evidence that counts.

## (a) Baselines any deep model must beat
1. Robust z-score of a few raw features (return, range, volume), as a one-line scorer.
2. Shrinkage-covariance Mahalanobis distance on the full feature vector.
3. kNN distance (fixed k, training-fold reference).
4. Isolation Forest.
5. Matrix-profile nearest-neighbour distance on one or two key channels.
6. Realised-volatility alone. Most anomaly scores on price data are volatility proxies, and the existing sizers may already use volatility. Test the score's information after controlling for volatility and the current model output (partial correlation or incremental fold-level lift).
7. A random score, run through the same fold protocol, to measure the noise floor.

## (b) Top-3 shortlist, to build only if a cheap screen says the score carries information
Screen first: compute baselines 1-4 per fold, and check whether the score's quantile buckets differ in forward outcome, or in the existing classifier's error rate, after controlling for volatility. If nothing shows, none of the deep options is justified.
1. **Conv or patch autoencoder, robust reconstruction error** (candidate 2). Same objective family as GANomaly's generator, no adversarial phase, sequence-aware.
2. **Deep SAD on the same encoder** (candidate 3). It is the only one that uses the sparse labels. Gate it on low correlation with the existing head.
3. **USAD with a conv encoder** (candidate 4), as the closest stable successor to GANomaly if a two-decoder, adversarial-flavoured scorer is wanted.

## (c) What would change the ranking
- If the screen shows the baseline scores are only a volatility proxy, drop all scorers and spend effort elsewhere in the project, not on a deeper model.
- If kNN or Mahalanobis helps but the autoencoder does not, move toward density or neighbour methods (including a conditional flow).
- If the signal lives in cross-pair structure (one pair's state relative to the others), GANF-style graph models and multi-pair inputs move up.
- If the signal is periodic (session or daily cycle), TimesNet or PatchTST scorers move up.
- If Deep SAD is highly correlated with the existing MLP head, it is redundant and drops out, and USAD moves up.
- If a finance-specific study appears showing otherwise, revisit the Anomaly Transformer and TranAD ranking.
