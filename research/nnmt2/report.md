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

## Follow-ups run 2026-11-01

### tbatr screen (`screen_tbatr.json`, pre-registered `preregistration_tbatr.json`): no candidate passes

OOF combiners over the vx heads (and the signal head) fitted to the ATR triple barrier `label:tbatr_buy`, scored
on the 385 early width-book trades (f01-f07). Best: vx/logit gap 0.063 but sign_folds 4; vxsig/hgb partial 0.182
but gap 0.038 (ARO reference gap 0.0575).

### MT2A (`NNMT2_LR_RI_TBA`, signal head on the ATR barrier)

f00: signal labels 40.4 / 20.6 / 39.0 (sell / hold / buy), val signal MCC 0.154. First stopped during f01 for MT2B;
resumed 2026-11-02 at the user's request and scored after cs_nnmt2b's result was known (see the addendum below).

### MT2B (`NNMT2_LR_RI_TBA_BT`): ATR-barrier signal head + binary trading head (trade = buy or sell) as a signal input

Instrument `instrument_tba_bt_f00.json` PASS; f00 trading 77.0 / 23.0 (no-trade / trade), val signal MCC 0.162.
Sizer score = (p_signal_buy - p_signal_sell + 1) / 2 on the width book, cs_aro design
(`research/head_sizer/nnmt2b/`, pre-registered before any MT2B weight existed; instrument PASS both halves).

| vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| cs_aro | 51.70 | 59.95 | -5.07 | -3.18 | WORSENED, p 0.02 |
| w_aro | 51.70 | 51.44 | -0.22 | +0.48 | UNCHANGED, p 0.93 |

**FAIL** (judge_one fails against both). It sizes no better than an even stake, and does worse than cs_nnmt2
(53.85, the fixed-% TB signal head). Risk is unchanged against cs_aro (Sharpe 2.44 vs 2.59, maxDD 5.06 vs 4.49,
both n.s.). Seed 2 not run (gated on PASS / margin-INCONCLUSIVE). MT2A (below) splits it.

### MT2A scored 2026-11-02 (`research/head_sizer/nnmt2a/`, resume rationale `addendum_resume.json`)

Same sizer readout as MT2B. The late half is blind for this arm; f00/f01 weights were kept from the first run.
Instrument PASS both halves.

| vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| cs_aro | 55.38 | 59.95 | -4.54 | -0.03 | UNCHANGED, p 0.13 (early WORSENED, p 0.008) |
| w_aro | 55.38 | 51.44 | +0.31 | +3.63 | UNCHANGED, p 0.12 |

**FAIL** (judge_one: FAIL vs cs_aro, PASS vs w_aro). Risk unchanged vs cs_aro (Sharpe 2.56 vs 2.59, maxDD 5.05 vs
4.49, both n.s.). Seed 2 not run.

Attribution (`compare_tba.json`, descriptive, judge_one with the prereg rule):

| arm | control | arm pp | control pp | early | late | paired |
|---|---|---:|---:|---:|---:|---|
| cs_nnmt2b | cs_nnmt2a | 51.70 | 55.38 | -0.53 | -3.15 | UNCHANGED, p 0.11 |
| cs_nnmt2a | cs_nnmt2 | 55.38 | 53.85 | -0.46 | +1.99 | UNCHANGED, p 0.67 |
| cs_nnmt2b | cs_nnmt2 | 51.70 | 53.85 | -0.99 | -1.16 | UNCHANGED, p 0.55 |

Reading: the ATR-barrier label is roughly neutral against the fixed-% TB label (late +2.0, early -0.5, n.s.), and
adding the binary trading input costs about 3.7 pp (mostly late). None of the differences is significant.

### MT2D scored 2026-11-02 (`NNMT2_LR_RI_TBA_BT_DIR`, `research/head_sizer/nnmt2d/`)

MT2B with a direction-only 2-class signal head (up / down on the ATR barrier; timeouts masked: no loss, excluded
from val MCC). Sizer score = p_signal_up. Instrument `instrument_tba_bt_dir_f00.json` PASS; arm instrument PASS both
halves (f04: 2 of 128 trades differ from the width book, within tolerance). f00 signal labels 50.9 / 49.1 (down / up),
best val signal MCC 0.062 (barrier-hit rows only; not comparable with the 3-class heads' MCC).

| vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| cs_aro | 57.62 | 59.95 | -1.71 | -0.62 | UNCHANGED, p 0.49 |
| w_aro | 57.62 | 51.44 | +3.14 | +3.03 | IMPROVED, p 0.016 (early IMPROVED p 0.03, late n.s.) |
| cs_nnmt2b (descriptive) | 57.62 | 51.70 | +3.36 | +2.55 | IMPROVED, p 0.003 |

**FAIL** (judge_one: FAIL vs cs_aro, PASS vs w_aro). Best of the NNMT2 sizers, and the direction-only head is a
significant improvement over MT2B's 3-class head (same model otherwise). Risk vs cs_aro: Sharpe 2.68 vs 2.59, maxDD
4.13 vs 4.49 (both n.s.); vs w_aro maxDD IMPROVED (4.13 vs 4.88). Seed 2 not run (gated on PASS / margin-INCONCLUSIVE;
the cs_aro gaps are 1.7 / 0.6 pp, so neither half is within the 1 pp margin rule's PASS condition).

### MT2E scored 2026-11-03 (`NNMT2_LR_RI_TBA_DIR`, `research/head_sizer/nnmt2e/`)

MT2A (no trading input, 3-class gbb trading head) with MT2D's direction-only signal head. Sizer score = p_signal_up.
Label instrument `instrument_tba_dir_f00.json` PASS; arm instrument PASS both halves (trade set = width book in every
fold). f00 best val signal MCC 0.077 (MT2D 0.062).

| vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| cs_aro | 54.89 | 59.95 | -4.28 | -0.78 | UNCHANGED, p 0.15 (early WORSENED, p 0.017) |
| w_aro | 54.89 | 51.44 | +0.57 | +2.88 | UNCHANGED, p 0.17 |
| cs_nnmt2d (descriptive) | 54.89 | 57.62 | -2.58 | -0.16 | WORSENED, p 0.006 |
| cs_nnmt2a (descriptive) | 54.89 | 55.38 | +0.26 | -0.75 | UNCHANGED, p 0.89 |

**FAIL** (judge_one: FAIL vs cs_aro, PASS vs w_aro). Risk vs cs_aro unchanged (Sharpe 2.59 vs 2.59, maxDD 4.21 vs
4.49). Seed 2 not run.

Attribution across the four ATR-label arms (2 x 2: head type x trading input):

| | 3-class head | direction-only head |
|---|---:|---:|
| no trading input | 55.38 (MT2A) | 54.89 (MT2E) |
| binary trading input | 51.70 (MT2B) | 57.62 (MT2D) |

The two factors interact: the direction-only head helps only with the trading input (+5.9 pp, p 0.003), and the
trading input helps only with the direction-only head (+2.7 pp, p 0.006; with the 3-class head it costs 3.7 pp,
n.s.). Without the trading input the head type makes no difference (-0.5 pp, p 0.89). So the earlier reading
("the trading input costs ~3.7 pp") holds only for the 3-class head. A reading consistent with this: p(trade)
supplies the "will it move" part, which the 3-class head already learns from its own label (redundant / noisy
there), and which the direction-only head cannot learn because its timeouts are masked.

### MT2T scored 2026-11-03 (`NNMT2_LR_RI_TBE` standalone, `research/nnmt2/mt2t/`)

NNMT as its own strategy, triple-barrier entries: enter where p(hit) x p(up | hit) >= the fold's threshold, rate-matched
to MT2B's p(trade) >= 0.80 on the validation tail (picks 0.37-0.43, `picks.json`). Heads: gbb trading head kept; hit
head (either 4xATR barrier within 48 bars) reads the vx heads; direction head reads vx + trading. Same exits as MT2B.
Instrument PASS 15/15 (thresholds loaded at 4 dp, 0 entry violations). Run notes: a memory kill during the pick, then
two set-up bugs caught by the instrument before any P&L read (no params snapshot -> thresholds not applied; 2 dp rounding).

| vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| mt2b (rule) | -25.85 | 52.31 | -49.35 | -28.82 | arm loses, p 0.000 |
| mt_lr_ri_g24 (descriptive) | -25.85 | 40.86 | -54.31 | -12.41 | arm loses, p 0.0001 |
| mt2d (descriptive) | -25.85 | 46.05 | -52.01 | -19.89 | arm loses, p 0.0002 |

**FAIL.** 2244 trades (mt2b 3293), -0.35 pp/trade (mt2b +0.21), win rate 0.69 (0.75); losing in 12 of 15 folds.

Why (descriptive): the score selects **calm** bars. Median ATR% at entry 0.002 vs mt2b 0.008 (4x lower); median p_vx48
0.80 vs 0.30; realised vol does expand after entry (fratio48 1.12 vs 0.91). The barrier is 4 x ATR, so on a calm bar a
"hit" is a ~0.8% move -- far short of the fixed 2.2% take-profit: take_profit exits 19% of trades (mt2b 40%), most
exits are unclog_12h / trailing stops (-3.8 pp). Within mt2tr neither factor ranks P&L (p_hit, p_up quintiles flat);
for mt2b, ATR% quintiles are monotone (-0.16 -> +0.81). So the label is learnable and the model predicts it, but an
ATR-scaled label paired with fixed-% exits rewards the wrong bars: the label and the exits disagree on what a win is.

### mt2tx scored 2026-11-03 (MT2T entries + the label's own barrier exits, `research/nnmt2/mt2tx/`)

User option 1 after MT2T: exits at the triple-barrier label's barriers (NNMT/_barrier_exits.py: +-4 x ATR14 from the
signal close, first closed candle past a barrier, else the 48th; next-open fill; every other exit off but the -17%
catastrophe stop). mt2bx = mt2b's entries + the same exits (attribution). Instrument PASS: entries clean, exit reasons
only barrier / stop / force_exit, replay of every barrier exit from the cache agrees on 100% (mt2tx and mt2bx).

| arm vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| mt2tx vs mt2b (rule) | -20.14 | 52.31 | -46.65 | -25.80 | arm loses, p 0.000 |
| mt2tx vs mt2tr | -20.14 | -25.85 | +2.70 | +3.02 | n.s., p 0.32 |
| mt2bx vs mt2b | 43.13 | 52.31 | +5.15 | -14.34 | UNCHANGED, p 0.64 |
| mt2tx vs mt2bx | -20.14 | 43.13 | -51.80 | -11.46 | arm loses, p 0.0003 |

**FAIL.** Matching the exits recovers only ~6 pp; under identical exits the triple-barrier entries lose 63 pp to the
gbb entries, so the entries themselves lose. Economics (descriptive): mt2tx's median barrier is 0.83% (mt2bx 3.37%);
at that size costs and the next-open fill make the payoff +0.85 / -1.34 pp (up / down), so break-even needs
P(up | hit) ~0.61 -- the direction head delivers 0.516 (mt2bx 0.548, 0.643 in its widest-barrier quintile, +0.92
pp/trade). 95% of mt2tx trades hit a barrier: the hit head is right, but it selects bars where a hit is cheap to
predict and too small to pay, and where direction has almost no skill.

### vx48 veto arms scored 2026-11-03 (`research/nnmt2/vx_veto/`)

Skip an entry whose own p_vx48_move is in the fold's top 20% (threshold = 20th pct of 1 - p on validation-tail
entry bars; vetoed share 0.200 on every fold). Instrument PASS (thresholds loaded, 0 entry / veto violations).

| arm vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| mt2b_vxv vs mt2b | 50.10 | 52.31 | -0.95 | -1.26 | UNCHANGED, p 0.74 |
| mt2tr_vxv vs mt2tr | -24.32 | -25.85 | -0.50 | +2.03 | n.s., p 0.44 |

**FAIL both.** The vol-oracle screen's descriptive +0.39 pp/trade (early, skipping the top 20% of p_vx48) does not
survive as an arm: 13% fewer mt2b trades, P&L slightly lower in both halves.

### mt2tev scored 2026-11-03 (MT2T entries ranked by expected value, barrier exits; `research/nnmt2/mt2tev/`)

User option 2 after mt2tx: same weights, exits and entry rate as mt2tx; entries ranked by EV = p(hit) x w x
(2 p(up) - 1) - 0.2% fees (w = the label's 4 x ATR14 barrier). Picks: rate-matched thresholds land near 0 (-0.00063 ..
+0.00035); only 1.3-7.7% of tail bars have EV > 0. Instrument PASS (entries clean, barrier-exit replay 3982/3982).

| mt2tev vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| mt2b (rule) | 35.21 | 52.31 | -14.13 | -2.97 | UNCHANGED, p 0.47 |
| mt2tx | 35.21 | -20.14 | +32.52 | +22.82 | IMPROVED, p 0.006 |
| mt2bx | 35.21 | 43.13 | -19.28 | +11.36 | UNCHANGED, p 0.73 |
| mt2tr | 35.21 | -25.85 | +35.22 | +25.84 | IMPROVED, p 0.003 |

**FAIL** vs mt2b (both halves negative; the gap is mostly early). But the EV ranking turns the triple-barrier entries
from -20 to +35 (+55 pp, IMPROVED): median barrier 3.58% (mt2tx 0.83%), P(up | hit) 0.566 (mt2tx 0.516, mt2bx 0.548),
+0.134 pp/trade (mt2tx -0.212). Under identical exits mt2tev now beats the gbb entries per trade (+0.134 vs mt2bx
+0.110) and in the late half (+11.4 pp, n.s.); it loses early (-19.3). mt2b's own exits beat the barrier exits for gbb
entries (mt2bx vs mt2b -9.2 pp, late -14.3), so part of the remaining gap to the bar is the exit set, not the entries.

### mt2tevo scored 2026-11-03 (mt2tev's EV entries with mt2b's own exits; `research/nnmt2/mt2tevo/`)

Like-for-like with the bar: same exit set as mt2b, mt2tev's EV-ranked entries and thresholds. Instrument PASS after an
amendment made before any P&L read (the own-exit vocabulary had omitted metric_overbought, which mt2b itself uses);
records regenerated after the amendment (deterministic).

| mt2tevo vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| mt2b (rule) | 40.64 | 52.31 | -15.58 | +3.91 | UNCHANGED, p 0.57 |
| mt2tev (barrier exits) | 40.64 | 35.21 | -1.45 | +6.88 | UNCHANGED, p 0.78 |
| mt2tr (same exits, p(hit) x p(up)) | 40.64 | -25.85 | +33.77 | +32.72 | IMPROVED, p 0.0006 |
| mt2bx | 40.64 | 43.13 | -20.73 | +18.24 | UNCHANGED, p 0.93 |

**FAIL** (early half negative). Halves: mt2tevo 22.68 / 17.97 vs mt2b 38.26 / 14.06. With the bar's own exits the
triple-barrier entries win the late half (+3.9, n.s.) and lose the early half (-15.6); the same early-loss / late-gain
pattern as mt2tev vs mt2bx. The EV ranking is the lever (+66 pp over mt2tr on the same exits, both halves); the exit
set adds ~5 pp (n.s.).

### MT2F scored 2026-11-04 (MT2T retrained on a floored barrier max(2%, 4 x ATR14/close); `research/nnmt2/mt2f/`)

NNMT2_LR_RI_TBF (key b9d535a9fc4190ca): both barrier labels (hit, signal) floored at 2% (10x the round trip), declared
before training from f00-window label stats (floor binds ~51% of bars; train hit share 72.3%). Same windows, seed,
heads and checkpoint rule as MT2T. Three post-model arms, thresholds rate-matched to MT2B on the validation tail.
Instrument PASS (all 45 arm-folds; mt2fev barrier replay 3677/3677).

| arm vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| **mt2fevo vs mt2b (rule)** | 32.17 | 52.31 | -16.65 | -3.49 | UNCHANGED, p 0.31 |
| mt2fevo vs mt2tevo (the floor, same design) | 32.17 | 40.64 | -1.07 | -7.39 | UNCHANGED, p 0.61 |
| mt2fr vs mt2b | -18.52 | 52.31 | -48.36 | -22.48 | ARM_LOSES, p 0.0002 |
| mt2fr vs mt2tr (the floor, plain score) | -18.52 | -25.85 | +0.99 | +6.33 | ARM_LOSES, p 0.52 |
| mt2fev vs mt2b | 31.92 | 52.31 | -13.19 | -7.21 | UNCHANGED, p 0.38 |
| mt2fev vs mt2tev (the floor, barrier exits) | 31.92 | 35.21 | +0.94 | -4.23 | UNCHANGED, p 0.83 |
| mt2fevo vs mt2bx | 32.17 | 43.13 | -21.81 | +10.85 | UNCHANGED, p 0.64 |

**FAIL** (both halves negative). Halves: mt2fevo 21.61 / 10.57 vs mt2b 38.26 / 14.06. The floor does not fix the plain
p(hit) x p(up) score (mt2fr +7 pp over mt2tr, n.s., still -18.5) and slightly lowers the EV arms (-8 / -3 pp vs
their unfloored twins, n.s.); the late-half edge of mt2tevo (+3.9) did not carry over (-3.5).

### MT2W scored 2026-11-04 (MT2T with the direction loss weighted by barrier size; `research/nnmt2/mt2w/`)

NNMT2_LR_RI_TBW (key af76bb4324474dc0): each signal row's focal loss x 2^(b/8), b = 8 x log2(w / 2%) quantised to 32
buckets, normalised to mean 1 over hit training rows (f00 quantiles 0.36 / 0.85 / 1.85). Labels, other heads, inputs,
checkpoint rule (unweighted val_signal_mcc) and entry rules are MT2T's. Best-epoch val_signal_mcc is 0.003-0.019 below
MT2T's on 14 of 15 folds (expected: the metric is unweighted). Instrument PASS (all 45 arm-folds; mt2wev barrier
replay 3699/3700).

| arm vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| **mt2wevo vs mt2b (rule)** | 23.37 | 52.31 | -27.30 | -1.65 | UNCHANGED, p 0.15 |
| mt2wevo vs mt2tevo (the weighting, same design) | 23.37 | 40.64 | -11.71 | -5.56 | UNCHANGED, p 0.31 |
| mt2wr vs mt2b | -23.87 | 52.31 | -49.79 | -26.39 | ARM_LOSES, p 0.0 |
| mt2wr vs mt2tr (the weighting, plain score) | -23.87 | -25.85 | -0.44 | +2.42 | ARM_LOSES, p 0.73 |
| mt2wev vs mt2b | 35.88 | 52.31 | -18.94 | +2.50 | UNCHANGED, p 0.47 |
| mt2wev vs mt2tev (the weighting, barrier exits) | 35.88 | 35.21 | -4.82 | +5.48 | UNCHANGED, p 0.97 |
| mt2wevo vs mt2bx | 23.37 | 43.13 | -32.45 | +12.69 | UNCHANGED, p 0.40 |

**FAIL** (both halves negative). Halves: mt2wevo 10.96 / 12.41 vs mt2b 38.26 / 14.06. As %/yr (pp / years):
mt2wevo 6.4 (early 5.6, late 7.3); mt2wev 9.7 (early 9.8, late 9.7 -- the most even split of any 041 arm, and its late
half beats mt2b's 8.2); mt2b 14.2 (19.4 / 8.2). The weighting does not close the early gap; with barrier exits it ties
its unweighted twin (+0.7 pp, n.s.).

### mt2wfix scored 2026-11-04 (two early-gap fixes on MT2W's weights; `research/nnmt2/mt2wfix/`)

From the early-gap diagnostic (`research/nnmt2/early_gap.json`): EV entries sit on wider barriers and lose on volatility
spikes. Post-model, same weights (key af76bb4324474dc0), same exits as mt2wevo, thresholds rate-matched to MT2B:
mt2wcap caps the EV barrier term at w <= 3%; mt2wspk vetoes entries where ATR14/close > the 90th percentile of its own
previous 672 bars. Instrument PASS on all 30 arm-folds after one check fix (below), no P&L read before it.

| arm vs | arm | control | early gain | late gain | paired |
|---|---:|---:|---:|---:|---|
| **mt2wcap vs mt2wevo (rule)** | 13.80 | 23.37 | -0.41 | -9.15 | UNCHANGED, p 0.62 |
| **mt2wspk vs mt2wevo (rule)** | -2.81 | 23.37 | -7.76 | -18.42 | ARM_LOSES, p 0.21 |
| mt2wcap vs mt2b | 13.80 | 52.31 | -27.71 | -10.80 | UNCHANGED, p 0.06 |
| mt2wspk vs mt2b | -2.81 | 52.31 | -35.05 | -20.07 | ARM_LOSES, p 0.01 |
| mt2wspk vs mt2wcap | -2.81 | 13.80 | -7.34 | -9.27 | ARM_LOSES, p 0.35 |

**Both FAIL.** %/yr: mt2wcap 3.8, mt2wspk -0.8, vs mt2wevo 6.4. The cap leaves the early half where it was (-0.4) and
costs the late half; the spike veto costs both: the wide-barrier / high-volatility entries carry more of the EV arm's
profit than its losses, so the early gap is not a wide-barrier problem.

Check fix (instrument, not the arm): the first check flagged 1 of 95 mt2wspk f02 entries (XRP 2023-07-15) as on a
vetoed bar. XRP's data resumes 2023-07-14 13:00 after the binance.us delisting; backtesting loads from there, so the
strategy's 672-bar window was not yet full (no veto, as specified), while the check's cache gap-fills the delisting with
flat bars (reference ATR ~0, veto everywhere). The check's spike replay now starts each pair at freqtrade's first real
candle (`_frame_start`).
