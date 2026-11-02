# 041 NNMT2 — binary move heads + a stacked signal head (2026-11-01)

PROVISIONAL — one era (2023-26), seed 1. Nothing adopted; adoption is the user's call.
Spec: `specs/041-nnmt2-stacked-signal/`. Pre-registration: `research/head_sizer/nnmt2/preregistration.json`
(ab8b802d, committed before any NNMT2 weight existed).

## What was built

- `NNMT/NNMT2Strategy.py` + `NNMT/NNMT2_LR_RI.py` (inputs = NNMT_LR_RI's raw8 + 24 indicators).
- Heads (`HEAD_SPECS`): trading (3-class, gbb_path, unchanged); vx8/16/48/96/192 (true 2-class, the
  vol-expansion ladder of `research/vx_heads`, k from `stage0.json`); signal (3-class, 034's triple barrier:
  48 bars, buy +2% before -5%, sell mirrored, sell wins), fed by its own LSTM encoding plus the five
  `p_vx*_move` under stop-gradient.
- `ClassifierTypeMLX.LSTM_HEADS` / `NNMTClassifierMLX_LSTM_Heads`: one LSTM per head, no shared trunk.
  `MLXClassifierMultiTask` generalised to declared head sets (bit-identical for NNMT: golden hash test).
- Monitor `val_signal_mcc`; task weights trading 1, signal 1, each vx 0.25.

## Instrument (T013, `instrument_f00.json`): PASS

Trading, signal and vx labels equal their references on every row of all 10 pairs; vx pooled positive rate
~0.40 on volume > 0 bars (band amended before training: gap-filled zero-volume candles inflate the all-bar
rate); the signal loss reaches no binary head (gradient cut); model key distinct from every NNMT key.
Sizer instrument (`research/head_sizer/nnmt2/instrument.json`): PASS both halves (0 entry violations, 0 tag
mismatches, thresholds loaded, capital ratio 1.012 / 0.995; trade set differs from the width book in f04 only,
within the allowance — stakes move the wallet).

## Verdict (T020, `research/head_sizer/nnmt2/verdicts.json`): FAIL

| arm | 15-fold pp | early gain vs cs_aro | late gain vs cs_aro | paired |
|---|---|---|---|---|
| cs_nnmt2 | 53.85 | **−4.08** | **−2.02** | WORSENED (p 0.03; early WORSENED p 0.02, late UNCHANGED) |
| cs_aro | 59.95 | — | — | — |
| w_aro | 51.44 | +0.77 / +1.64 for cs_nnmt2 | | UNCHANGED (p 0.36) |

Passes vs w_aro (both halves positive, n.s.), fails vs cs_aro in both halves. Sharpe and maxDD unchanged
vs cs_aro (early maxDD WORSENED). The late half was blind.

## Diagnostics (T021, `diagnostics.json`, descriptive)

- **The binary heads learn their labels.** Test-window AUC vs realised vx_H: vx8 0.66, vx16 0.69, vx48 0.72,
  vx96 0.74, vx192 0.76, both halves alike; persistence AUC 0.46–0.57.
- **The signal head does not rank width-book trades.** On the 412 early trades: gap at share 0.017
  (f01-f07 0.006), partial ρ | bb_width 0.002, ρ with atr_pct_roll **−0.26** (ARO +0.32), ρ with ARO 0.21.
  The OOF logistic combiner on the same five vx outputs does better (gap 0.047, partial 0.10) but is below
  ARO (gap 0.065 / 0.058, partial 0.12 / 0.13).
- Reading: the vx information exists and is learnable, but the TB-trained signal head turns it into a score
  that leans *against* volatility — the opposite of what pays in the width book. Consistent with vx stage 2
  (`research/vx_heads/stage2.json`): no vx head passed the beyond-vol screen there (vx192 gap −0.016,
  beyond-vol wrong sign), so the move heads carry volatility, which the width book already prices.
- f00 training: signal val MCC 0.182 → 0.191 (barely above its first epoch); the monitor stopped at epoch 25
  while the trading head was still improving.

## MCC comparison (follow-up, `mcc_compare_f00.json`, descriptive)

Same f00 validation-tail rows (54,819; volume > 0, last 48 bars excluded), argmax of sell/hold/buy:

| model | MCC | recall sell / hold / buy | buy AUC |
|---|---|---|---|
| NNMT2 signal head (MT2_f00) | 0.192 | 0.24 / 0.86 / 0.21 | 0.594 |
| 034 LS_TB (ARO architecture trained directly on the TB label) | 0.184 | 0.23 / 0.77 / 0.34 | 0.594 |

The low MCC is the **label's ceiling**, not an NNMT2 limitation: a single-task model trained on the label
reaches the same MCC and the same buy AUC. The stacked vx inputs neither help nor hurt the fit; NNMT2 leans
more to hold.

## Gated runs

- T022 ablation (no stacked inputs): **not run — T020 = FAIL.**
- T023 seed 2: **not run — T020 = FAIL.**

## Open follow-ups (user's call)

- Weighted monitor (signal MCC plus the other heads' MCCs) and the trading head as a further stop-gradient
  input to the signal head (assessed 2026-11-01, not built).
- The signal head's sign against atr_pct_roll suggests the TB label (fixed % barriers) rewards calm pairs;
  an ATR-scaled barrier would remove that tilt (prior art: the ATR-barrier study, `research/tb_model`, whose
  tb sizer arms failed as plain trained-in labels, not as a stacked head).
