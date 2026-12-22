# Anomaly training diagnostics (backlog B04)

## Run 1 — 2026-12-21, NNGANomaly_MLX (LSTM), 720 days, from scratch

- **GAN phase: healthy.** 100 / 100 epochs, generator loss 11.36 → 6.01 (never rose), discriminator 0.44 → 0.20,
  largest generator gradient norm 40.3, no non-finite value (`GANOMALY_DIAG`). 520,070 normal and 86,256 signal
  samples.
- **Classifier phase: failed.** The head's loss went NaN at epoch 47, batch 230 (validation loss had been falling:
  0.125 → 0.109). The existing guard refused to save NaN weights, so the backtest stopped with no trades.
- **Mechanism.** The head's gradients are clipped by `scale = max_norm / total_norm`. One non-finite gradient makes
  the total norm NaN, the scale NaN, and every gradient NaN: one bad batch poisons all weights in a single step, and
  the next batch's loss is NaN. Clipping does not protect against a non-finite gradient; it spreads it.
- **So "training fails often" is the classifier head, not the GAN.**

## Change after run 1

Before each head update: if the gradient norm is not finite, the batch is skipped and recorded (epoch, batch, loss,
largest encoder output). A healthy run never takes that branch. Each classifier phase prints a `CLF_DIAG` line
(skipped batches, largest gradient norm, epochs, best validation loss). Run 2 measures how often batches are
skipped and whether the phase now finishes.
