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

## Run 2 — 2026-12-21, same run with the skip guard

- **Deterministic:** every GAN-phase loss equals run 1 to the last printed digit; the first skipped batch is
  epoch 47, batch 229 (run 1 failed at batch 230: the loss check fires one batch after the bad update).
- **Classifier phase finished:** 100 / 100 epochs, best validation loss 0.1045, largest finite gradient norm 0.62.
- **3,138 batches skipped** for a non-finite gradient, none before epoch 47, more in each later epoch. Their losses
  were finite (0.11–0.14) and the encoder outputs small (|z| ≤ 2.2): the non-finite values come from the head's
  backward pass, not from the data.
- **Over-fitting at the same time:** training loss 0.122 (epoch 40) → 0.051 (epoch 99) while validation moved only
  0.1086 → 0.1045; early stopping never fired (each tiny improvement reset it).
- Backtest (binance.us config, 2024-12-31 → 2026-12-21, not the research harness): 852 trades, +10.19 % over two
  years (market +33 %), win 57.6 %, largest drawdown 4.05 %.

**Reading:** as the head over-fits, its softmax saturates (probabilities of exactly 0 or 1 in float32), and the
gradient of `log(clip(softmax(logits)))` becomes non-finite. The standard remedy is to compute the cross-entropy from
the logits with a log-softmax (numerically stable) instead of taking the log of clipped probabilities.

**Next (run 3):** the head returns logits; the loss uses log-softmax; prediction applies softmax afterwards. Expected:
0 skipped batches. A slightly different loss path changes the healthy numbers a little, so run 3 is compared with
run 2 on the same backtest.
