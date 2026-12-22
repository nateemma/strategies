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

## Run 3 — 2026-12-22, log-softmax loss

- **GAN phase:** 100 / 100 epochs, clean (generator loss 11.34 → 6.10; runs 1–2: 11.36 → 6.01). The GAN phase does
  not use the changed loss, yet its numbers differ slightly from runs 1–2, which matched each other exactly. Not
  explained yet; run 4 vs run 3 tests whether training is still repeatable. (Run 2's saved model was moved to
  `saved_data/_archive/` first: same model key, so it would otherwise have been loaded instead of retrained.)
- **Fewer skipped batches, not zero:** 860 (run 2: 3,138), the first at epoch 67, batch 106 (run 2: epoch 47).
  Losses at the skipped batches were finite (0.107–0.136) and |z| ≤ 2.2 again. Best validation loss 0.1033 (run 2:
  0.1045), largest finite gradient norm 0.60.
- Backtest (same binance.us config and window as run 2): 821 trades, +8.92 % over two years (run 2: 852, +10.19 %),
  win 56.3 %, largest drawdown 4.84 %, market +33.7 %.

**Reading:** the log-softmax removed one source of non-finite gradients but not the main one. A finite loss with a
non-finite gradient points to an operation whose backward pass is unsafe. MLX's `nn.elu` is
`where(x > 0, x, exp(x) - 1)`; the gradient of `where` also differentiates the unused branch, so for x > ~88
(float32) `exp(x)` is inf and the gradient is inf × 0 = NaN. Checked directly: `grad(elu)` at 89 and 200 is NaN.
The head can reach such inputs: its saved weights bound fc1's outputs near 74 (largest row L1 norm 32 × |z| 2.2 +
bias 3), training-mode dropout scales them by 1 / 0.6, and fc2's weights reach 4.7, so fc2's pre-activations pass
88 in training (never in evaluation, where dropout is off, which is why validation stays finite).

**Next (run 4):** the head uses an ELU with identical values (`exp` argument clamped to ≤ 0, checked equal to
`nn.elu` on −50 … 200) and a finite gradient. Expected: 0 skipped batches; if training is repeatable, run 4's GAN phase
equals run 3's and its classifier matches run 3 until the first batch run 3 skipped.

## Run 4 — 2026-12-22, safe ELU

- **Repeatable:** the GAN phase equals run 3's to the last printed digit (generator 11.340474 → 6.10138, largest
  gradient norm 39.9891), and the classifier's printed losses equal run 3's through epoch 60.
- **0 skipped batches**: the classifier trains all 100 epochs on every batch. Best validation loss 0.1032 (run 3:
  0.1033), largest gradient norm 0.64.
- Backtest (same config and window): 820 trades, +9.06 % over two years, win 56.3 %, largest drawdown 4.60 %,
  market +33.7 %. Within noise of runs 2–3 (+10.19 %, +8.92 %): the fix makes training sound, it does not by itself
  change what the model can do.

**Correction to the run 2 and run 3 readings.** The printed training loss is the sum over the batches that were
used divided by *all* batches, skipped ones included. As the share of skipped batches grew each epoch, the printed
training loss fell (run 2: 0.051 at epoch 99; run 3: 0.082) — that was the reporting, not over-fitting. With nothing
skipped, run 4's training loss at epoch 99 is 0.116 against a validation loss of 0.103. The single cause of the
non-finite gradients was the ELU gradient (shown directly); the log-softmax loss (run 3) is still the better loss,
but the saturated softmax was not the main cause.

**B04 result:** the MLX GANomaly now trains cleanly in both phases with a deterministic, repeatable result. Fixes:
non-finite guard and diagnostics (both phases), log-softmax loss, safe ELU in the classifier head. The value
question (does the anomaly score carry information?) was answered by 094 (`research/anomaly_screen/`): no score
passes as a veto. B06 (walk-forward harness) stays blocked on that.
