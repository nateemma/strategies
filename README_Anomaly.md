# Anomaly family

Strategies in `Anomaly/` treat the book's buy and sell bars (5–10 % of bars, by the label) as departures from
"normal" bars. A model learns what normal 15-minute windows look like; a small head then classifies each window as
Hold / Buy / Sell from the model's summary of it.

Status (2026-12-21): **not on the current research harness.** The family was last judged in June 2026 on a single
720-day binance.us backtest with parameters tuned on the same window. It has not been run through the walk-forward
folds, Kraken costs, 1-minute detail, the 2022 stress test or the cash floor. Backlog items B04–B07
(`docs/BACKLOG.md`) bring it up to date.

## Classes

| Strategy | Classifier | Backend | Notes |
|---|---|---|---|
| `NNAnomalyStrategy` | `NNAnomalyClassifier` (Dense / LSTM / Attention / Transformer autoencoder + head) | Keras | The original family base |
| `NNGANomalyStrategy` | `NNGANomalyClassifier` | Keras | **Known broken** (2026-06): its three training phases do not share weights, the discriminator never couples, and mixed precision overflows. Use the MLX port |
| `NNGANomaly_MLX` | `NNGANomalyClassifierMLX` (LSTM by default) | MLX | Working GANomaly: encoder → decoder → second encoder with adversarial feature matching |
| `NNAnomaly_MLX` | `NNGANomalyClassifierMLX` with `adv_weight = 0` | MLX | The same model without the adversarial term (ablation) |

## How the MLX GANomaly trains (`Anomaly/NNGANomalyClassifierMLX.py`)

1. **GAN phase**, on normal (Hold) windows only: the generator (encoder, decoder, second encoder) learns to rebuild
   the window (L1), keep its latent summary consistent (L2), and match the discriminator's features of real windows
   (adversarial term, weight `adv_weight`). 100 epochs.
2. **Classifier phase**, on all windows: the encoder is frozen; a small dense head learns Hold / Buy / Sell from the
   encoder's latent vector, with inverse-frequency class weights (without them the head collapses to all-Hold), early
   stopping on validation loss, and the best-validation weights restored.

How the windows are summarised matters: the Dense encoder flattens the window (no notion of order), and the LSTM
encoder keeps only the last time step. The head sees only that latent vector.

## Diagnostics (B04, 2026-12-21)

Both phases print one machine-readable line per training:
- `GANOMALY_DIAG {...}`: epochs done, generator loss first / last / lowest, largest gradient norm, discriminator loss,
  a divergence flag, and where a non-finite value stopped the phase (the last good weights are restored).
- `CLF_DIAG {...}`: batches skipped for a non-finite gradient (epoch, batch, loss, largest encoder output), largest
  gradient norm, epochs, best validation loss.

Count failures across runs with `grep -h "_DIAG" <logs>`.

**Finding** (`research/anomaly_diag/RESULTS.md`, runs 1–4): the GAN phase trains cleanly; the failures came from the
classifier head. MLX's `nn.elu` has a NaN gradient for inputs above ~88 (the unused `exp` branch overflows), which
training-mode dropout made reachable; one such gradient used to poison every weight through the gradient-clipping
step. The head now uses an ELU with the same values and a finite gradient, and the loss is computed from the logits
(log-softmax). Run 4: 0 skipped batches, repeatable to the last digit.

## Running

From the repository root, with the freqtrade environment loaded and the venv on the PATH:

```sh
set -a; . ~/.freqtrade_env; set +a; export PATH=$PWD/.venv/bin:$PATH
zsh user_data/strategies/scripts/test_strat.sh -n 720 Anomaly NNGANomaly_MLX
```

`-f` (force retrain) does not work for these classes: they predate the model-key resolver, so the script cannot find
their model path. A class with no saved model trains from scratch anyway.

## What comes next (backlog)

- **B05** value screen: does an anomaly score add information beyond simple baselines (robust z-score, Mahalanobis,
  nearest-neighbour distance, Isolation Forest, matrix profile) and beyond realised volatility alone?
- **B06** bring the family onto the walk-forward harness, only if B05 shows information.
- Architecture options, ranked: `research/literature/anomaly_arch.md`.
