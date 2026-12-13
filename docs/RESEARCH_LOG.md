# Research log

One line per study, newest first. Each line gives the verdict and where the evidence lives. The evidence is the
pre-registration, the verdict JSON, the scripts and the commit history in the linked folder. Spec folders
(`specs/NNN-*`) hold the design documents where a study had one.

Appended by the `record-result` skill (`.claude/skills/record-result`) after every verdict. Lines above 2026-11-27
were back-filled from the working notes; check the linked verdict file before quoting a number.

**Reading the verdicts**
- **Halves:** walk-forward folds f00–f14 (2023–26) are split into *early* (f00–f07) and *late* (f08–f14). An
  edge must show in both halves; "late PASS, early fails" is a FAIL.
- **PROVISIONAL:** one training seed, or the late half was not blind. It still needs fresh data, i.e. a forward
  fold.
- **Tiers** (since 2026-11-27): KEPT_STRONG / KEPT / DROPPED. A return bar such as 10 %/yr is a goal, not a filter.
- **Placebos:** random arms that remove or resize the same share of trades. An arm must beat them, not just the
  comparator.
- **Books:**
  - `cs_aro` = the NNNC reference book: the ARO model as a stake sizer on the width book.
  - `w_free` = the model-free Bollinger-width book; it is the bar every model change must beat.
  - `all3k` = cs_aro with stake up to the fillable cap.

## Open / waiting

| Study | State | Where |
|---|---|---|
| Kraken candidate stack: all3k + run-level tree veto | Part A DROPPED (veto adds nothing on all3k late); **all3k alone stays the Kraken candidate**; part B forward fold f15 runs after the GPU queue | `research/calib_sizer/` (`preregistration_stack.json`, `stack_verdict.json`) |
| Kraken live readiness | Checklist written, NOT STARTED; live candles = backtest candles on 100% of compared bars | `research/venue_kraken/LIVE_READINESS.md`, `live_candles.json` |
| 073 move to Kraken (072 price test, B1 tree sizer, Phase B) | NNNC transfers; B1 tree sizer PASS (PROVISIONAL), late +1.27. B1 native retrain (%/yr, taker / maker): cs_aro early 13.95 / 18.57, late −2.97 / +2.16, no better than the frozen binance.us model; all3k native early 29.9 / 38.9, late −23.9 / −14.4, slightly better than frozen but late still negative and below the binance.us book at Kraken fees (late +5.9 / +10.2). B2 (label thresholds, %/yr taker): CONFIRMED by its rule but marginal. Early: 0.02 (B1) 13.95, 0.03 13.98, 0.04 13.90 (a near-tie; 0.03 selected, 258018e4). Late on B2's readout: 0.02 −3.74, 0.03 +0.11, 0.04 −1.29 (f7ba4789). That readout scores the late folds without the early months, so the first late month gets a worse fee tier; on B1's full-history basis late is 0.02 −2.97, 0.03 +0.70, 0.04 −0.54 -- same verdict. One seed, no placebos; 0.03 late is still below the binance.us control at Kraken fees (+1.7). B3 (re-confirm Phase A picks on the native model) VOID: Phase A confirmed nothing (spaces a/b/c). B4 (mainline g03 model for a future Kraken dry-run, engineering only): trained on Kraken candles 2021-01-01 to 2026-09-07, check PASS (training and /USD dry-run configs load the same weights); agree threshold 0.7573 (share 0.5, 677 run starts, validation tail 2025-07-19 to 2026-09-07), applied 2026-12-07 when the Kraken dry-run started. Trap: a mainline class has no training window, so the width book's cut lookup failed (key None); it now uses f14's cut, as the 2022 stress test did (9ca0ad15). Earlier B2 eval failures (11-29, 12-03) were a zsh quoting bug in the chain (`--folds` passed as one word), fixed 2448500a G03 CONFIRMATION (seed 2 + 10 random-sizing placebos per seed, preregistration_g03_confirm.json): KEPT_STRONG, instrument PASS. %/yr taker (maker): g03 seed 2 early 13.39 (17.93), late −0.93 (+4.19) vs g02 seed 2 12.99 (17.66), −3.51 (+1.63); g03 − g02 seed 1 +0.03 / +3.67, seed 2 +0.40 / +2.58. Seed means taker: g03 13.69 / −0.12, g02 13.47 / −3.24. g03 beats 10/10 placebos in both halves on both seeds (best placebo late −3.46 seed 1, −3.24 seed 2), so the model's agree sizing beats random sizing of the same entries. 0.03 is confirmed over 0.02, mainly in the late half; the early gain is a tie. Late g03 is still about break-even at taker and below the binance.us control at Kraken fees (+1.7 taker); not worthwhile (>10 %/yr both halves) on either seed (ef57ec7b) G03 + TREE COMBINED SIZER (mean of g03's and the Kraken tree's tail ranks, share 0.5; preregistration_g03_tree.json, adb52f20): DROPPED, instrument PASS. %/yr taker (maker) early / late: combined seed 1 13.14 (17.68) / −1.72 (+3.38), seed 2 12.99 (17.41) / −0.97 (+4.10); g03 alone 13.98 / +0.70 and 13.39 / −0.93; tree alone 15.82 (20.07) / −3.28 (+1.79). The combined score lands between the two: the tree is better early, g03 better late, so it beats neither in both halves. It beats its random placebos (7/10 early seed 1, otherwise 10/10). The scores' tail ranks correlate 0.36–0.79 per fold. g03 alone stays the Kraken candidate (08ee7db1) | `research/venue_kraken/`, `research/wallet_bind/`, `specs/073-move-to-kraken/` |
| 058 forward-label harness, m1 matrix (122 cells; 18 W256 cells gated; 1 not run) | m1 DONE 2026-12-03: 103 cells all MODEL_FAIL (1 not run: memory preflight). Nearest misses: future_sharpe_nomask raw8 W64, all 6 architectures (LSTM m/l, Transformer, TCN, XLSTM, MLP) beat linear and tree in both halves (early ~0.528 vs 0.515/0.523, late ~0.505 vs 0.502/0.503) but fail the above-chance check; raw8_xa lifts late (~0.51-0.52) but loses to linear early (0.526 vs 0.532). m1c and the stacking screen still queued | `research/flh/`, `docs/FLH.md`, `specs/058-forward-label-harness/` |
| 053 depth gate, forward reading | WAITING (~30 losers ≈ May 2027) | `research/depth_gate/` |
| 036 realistic P&L (live dry-run depth recording) | Recording; the cost gate opens ≈ 2027-01 | `research/live_pnl/`, `specs/036-realistic-nnnc-pnl/` |

## Closed

| # | Study | Verdict | Where |
|---|---|---|---|
| f15 | Blind fold of the kept candidates (train to 2026-09-06, test 2026-09-07 .. 12-06, 90 days, seeds 1 + 2; preregistration 56b4ba0b) | Instrument PASS. **all3k PASS**: seed-mean 9.99 pp (45.9 / 35.2 %/yr) vs cs_aro 2.34 pp; daily-difference 95% CI −20 .. +1441 USD (just spans 0). **cs_aro FAIL**: 2.34 pp (8.8 / 10.3 %/yr) vs w_free 2.57 pp (10.4 %/yr); CI −384 .. +364 (a tie). **Kraken g03 FAIL**: taker −24.1 %/yr both seeds (maker −18.8) vs g02 −20.2; beats 0/10 placebos on either seed (placebos −23.0 .. −4.0). On this fold the agree sizing of both Kraken models did worse than random sizing of the same entries, and every Kraken book lost money; binance.us cs_aro at Kraken fees −4.2 / −2.1 taker. One fold, no halves: a FAIL means the effect does not show here, not that it reversed. The Kraken dry-run bot uses cut 0.0784; the causal cut for its model is 0.0944 (used here); not changed (9d4cb7c6) | `research/forward_f15/` |
| 058 m1c (Transformer v2, looped Transformer ± Model Carving, oversized L0-gated Transformer; ret_sign_h48 × raw8_xa W64) | **5/5 MODEL_FAIL**; return AUC early/late: v2 0.520/0.519, loop4 0.519/0.494, loop4c (carving) 0.511/0.509, l0w 0.494/0.497, l0s 0.503/0.514; linear 0.526/0.520, tree 0.531/0.522; none beats either baseline in either era. Gates: carving cut 15 of 16 sublayers on every fold (one attention sublayer left; no FFN), with no loss of return AUC vs the uncarved loop; strong L0 closed every FFN unit on 4/6 folds and most heads in the later layers, weak L0 closed almost nothing. Reading: on these inputs almost none of the capacity is used; the sizing question has no answer above chance. | `research/flh/matrices/m1c.json`, `m1c_table.md`, `m1c_gates.json` |
| Stacking screen of 103 m1 nets | Pre-registered verdict **stack_adds NO, probabilities_vs_decisions NOT_SHOWN**. Return AUC early/late: probability stack 0.502/0.504, decision stack 0.525/0.522, mean 0.514/0.520, linear-on-inputs 0.520/0.521, best single cell 0.536/0.536; every difference CI spans 0. | `research/stack_nets/` |
| cs_aro 2022 stress test (seed 1 + seed 2, descriptive vs the return goals) | 2022: −11.7 pp both seeds (goal ≥ −15: **MET**); chained 2022 drawdown −27.1 / −25.7 % (goal ≤ 25 %: **NOT MET**); full cycle 10.31 / 9.71 %/yr (goal ≥ 10: **SPLIT**). Same entries both seeds (the model only sizes); ARO standalone −7.6 / −9.2 pp. | `research/bear2022/` |
| 058 mt2drsxa | NNMT2 signal head on the best m1 label (48-bar return sign) + cross-asset inputs, rest = mt2d | Card **MODEL_FAIL**: return AUC early 0.524 [0.496, 0.554] (CI spans chance), late 0.528 [0.504, 0.553] but below linear on the same inputs (0.538; model − linear −0.010 [−0.024, +0.004]). Standalone vs mt2d **FAIL**: 30.2 vs 46.1 pp (8.2 vs 12.5 %/yr), early −8.2 pp, late −7.6 pp; paired −12.1..+3.6 %/yr, p 0.29 (not significant; mostly retrain drift, entries come from the trading head). Combining the two November halves adds nothing over either; mt2d stays the NNMT2 reference | `research/nnmt2/rsxa/`, `research/model_check/runs/nnmt2__NNMT2_LR_RI_TBA_BT_DIR_RSXA__058_mt2drsxa/` |
| 058 m1 follow-ups (TB direction) | Direction readout: buy-vs-sell AUC 0.53–0.55, CI > 0.5 both eras on 18/24 triple-barrier cells. Baselines: linear/tree 0.52–0.53 (also > 0.5); BEYOND_BASELINES on 1/24 (raw8_xa W64 LSTM m, +0.018/+0.022, lower CIs 0.001/0.005). Move/direction screen (p(up\|move) within the top-20 % p(move) and top-20 % Bollinger-width bars): **FAIL** — early passes both (AUC 0.53, top−bottom tercile +28 / +61 bp), late does not (AUC 0.520 [0.500, 0.540], +9 / +51 bp, CIs span 0). Separate NNMT2 move/direction heads not earned. | `research/flh/` (direction_baselines.json, move_direction_screen.json, matrices/) |
| 070 pair universe | Stage 2 **FAIL** (run pu1, width book w_free_b150w, net5 USDT): early selected +1202 vs current +972 / random mean +1052 (rank 5 of 11, pass); late selected −38 vs current +87 / random mean +59 (rank 8, fail). No arm earned; current pair list stays. | `research/pair_universe/` |
| 076 | Option-flow screen (Deribit BTC option trades; free window only, 2024-12..2026-09) | NO_SIGNAL: put/call volume, taker put buying and OTM put-call IV skew neither gate (fear -> cut) nor split (side learnt on A, tested on B) beyond the shift nulls; 222 + 328 trades. 2022 untestable (Deribit's free history keeps ~2 years); NO_SIGNAL means paid 2022 option data is not justified by this screen | `research/option_flow/` |
| 074 | NNMT2 head fusion (LSTM summaries / attention over heads / across pairs vs linear on head probabilities) | NOT_THERE for every arm on both models (mt2drs, mt2d): gains over the head-probability comparator -0.003..+0.015 return AUC, every CI spans 0. The one-probability channel between heads is not the bottleneck; step 2 (GPU attention combiner) not eligible | `research/head_fusion/` |
| 075 | DVOL (crypto implied-vol) regime gate, on 051's harness and trades | NO_CANDIDATE: 0/4 BTC DVOL gates (level spike, 7-day rise, vol premium over realised, low level) pass every era; 0/3 sizer splits. Best 2022 avoider, vol premium high: avoids +1036 USDT in 2022 but forgoes +1964 in 2023–26. Skew / term structure untested (no free historical option chains) | `research/dvol_gate/` |
| 071 | Venue price: width book on Coinbase candles | MIXED: early the arm makes 21.5 %/yr at binance.us costs (14.4 at the Kraken tier, 8.8 at Kraken base) vs control net 1045; late −1.0 %/yr (−8.9 / −15.0 at Kraken) vs control +152 net. Gross per trade 128 vs 163 bp early, 16 vs 41 bp late. Coinbase prices do not carry the book | `research/venue_price/` |
| 069 | Model type: tree / linear in place of ARO's LSTM as the cs_aro score | Tree PASS (PROVISIONAL, one seed, cs_aro halves not blind): vs width +3.26 / +5.03 pp, vs control +3.83 / +5.94 pp, Sharpe unchanged; vs cs_aro FAIL (−1.59 / +1.37). Linear FAIL (early −1.64 vs width). Candidate: cs_tree as a cheaper ARO substitute, not an upgrade | `research/model_type/` |
| 058 | Long-context check (gates m1 W256 cells) | INCONCLUSIVE as registered (liveness tolerance too tight); by the card null rule STAYS_GATED: 256- vs 64-bar summaries give the card baselines no return AUC gain with CI > 0 in any era, label or model (early ≤ +0.0005); 64 vs 16 adds nothing either. Lesson: set a null tolerance from its own bootstrap SE, not a fixed number | `research/flh/long_context.json`, `research/flh/diagnosis/long_context.md` |
| — | Calibrated sizing; Kraken tree veto arm (2026-11-24..27) | binance.us: nothing. Kraken veto on the base book: +1.7 / +2.4 %/yr, FAIL vs placebos (early rank 2/11). Lessons: per-bar placebos re-enter on the next bar; placebos must remove at the arm's level | `research/calib_sizer/` |
| 063–068 | Cross-venue (global→US price gap) | Standalone = stale-print artefact; gap SIZER FAIL on early by a hair (rank 1/11 both halves); best late +8.07 %/yr. 068 2022 window (2026-11-29): FAIL, combo +1.4 %/yr vs control, rank 3/11, CI spans 0 (whole year negative for both). Forward look 2 (09-10..11-25, interim, descriptive): combo +24.5 net5 vs control, rank 1/11; decisive look 2027-03-07 | `research/xvenue/`, `research/wsizer/` |
| 062 | dir_mkt selector | FAIL, both arms ≈ 0 | `research/xsel/` |
| 061 | Range-hit width sizer | FAIL on early only (early +0.86, CI spans 0; late +5.5 %/yr) | `research/wsizer/` |
| 060 | Range-hit width filter | FAIL (late +4.4 %/yr, early −5.0); placebos not share-matched | `research/wfilter/` |
| 059 | Label discovery | 2 volatility width filters late-confirmed; no direction label | `research/fld/`, `specs/059-label-discovery/` |
| 058 T038 | NNNC class weighting | TIE, no arm | `research/flh/` |
| 057 | Model check (cards for every model) | Most models MODEL_FAIL (a linear/tree model matches the net); q90 entry late PASS, early n.s.; shared-scaler finding immaterial | `research/model_check/`, `research/entry_q90/`, `docs/MODEL_CHECK.md`, `specs/057-model-check/` |
| 055–056 | ZLEMA oracle; ZLEMA-target retrain; ATR / bb_width sizers and filters | Retrains FAIL; bb_width filter PASS both halves (CI spans 0); blind f15 fold deferred | `research/zlema_oracle/`, `research/zlema_target/`, `research/atr_sizer/`, `research/book_gates/` |
| 054 | Depth sizer | PASS (non-blind): +12.15 pp vs w_free, +7.90 on cs_aro; no live data source | `research/depth_sizer/`, `research/sizer_adoption/` |
| 053 | Depth gate | FAIL, sign reversed (losers had deeper books); reversed sizer HIST PASS | `research/depth_gate/` |
| 052 | Bear fixes (profit lock, cascade cap) | FAIL: each trades 2022 against 2023–24 | `research/bear_fixes/`, `research/bear_anatomy/` |
| 051 | Non-price regime gate (12 gates) | NO_CANDIDATE | `research/nonprice_gate/`, `specs/051-nonprice-regime-gate/` |
| 050 | Koopman / DMD | NO_CANDIDATE (forecasts worse than AR(4)) | `research/koopman_dmd/`, `specs/050-koopman-dmd/` |
| 049 | Non-linear noisy state-space filters | NO_CANDIDATE (earlier crossovers don't pay after costs) | `research/nonlinear_noisy/`, `specs/049-non-linear-noisy/` |
| 048 | Burst sizer forward check | INCONCLUSIVE (−0.26 pp, CI spans 0) | `research/burst_forward/`, `specs/048-burst-sizer-forward/` |
| 047 | Crossing-event value of information | NO_CANDIDATE | `research/crossing_voi/`, `specs/047-crossing-event-voi/` |
| 046 | dymi burst sizer | PASS (PROVISIONAL) +11.99 pp, both halves; forward 048 inconclusive | `research/burst_sizer/`, `specs/046-dymi-burst-sizer/` |
| 045 | Indicator value-of-information screen | Candidate: dymi_period < 14 (volatility burst) → 046 | `research/indicator_voi/`, `specs/045-indicator-voi-screen/` |
| 044 | Width-expansion oracle | DONT_BUILD: no ceiling (even perfect knowledge loses to the width book) | `research/width_oracle/`, `specs/044-width-expansion-oracle/` |
| 043 | Degraded-oracle sweep (Ichimoku leak) | DONT_BUILD: break-even accuracy 0.60–0.68 vs achievable ≤ 0.52 | `research/leak_oracle/`, `specs/043-degraded-oracle-sweep/` |
| — | Cross-sectional rank-IC screen | 0/30; daily reversal real gross but loses to costs | `research/xsec_screen/`, `research/reversal_selector/` |
| — | NNNC first uses (rate cap, GARCH, rolling poles) | Nothing passes; high-vol entries are cs_aro's best trades | `research/rules_sandbox/` |
| 042 | Rules sandbox (freqtrade-free post-model screens) | BUILT; matches freqtrade on holdout | `research/rules_sandbox/`, `specs/042-rules-sandbox/` |
| 041 | NNMT2 (per-head LSTMs, stacked signal head) | cs_nnmt2 sizer FAIL vs cs_aro; triple-barrier MCC 0.19 is the label ceiling | `research/nnmt2/`, `research/head_sizer/`, `specs/041-nnmt2-stacked-signal/` |
| 040 | NNMT parity heads | g24 and tr_scale ADOPTED; auxiliary heads not useful | `research/nnmt/`, `specs/040-nnmt-parity-heads/` |
| 039 | NNPredict | Standalone loses; gbb gate adopted; exc32 sizer improves w_aro, ties cs_aro | `research/nnpredict/`, `specs/039-nnpredict-improvement/` |
| 038 | Close-price forecast (13 methods × N=1–96) | All FAIL vs a 30 bp round trip | `research/forecast/`, `specs/038-close-forecast-study/` |
| 037 | Indicator screen | CLOSED; HGB on label:buy 0.625 late vs ARO 0.60 → HGB sizer (PASS vs width, not better than cs_aro) | `research/indicator_screen/`, `research/hgb_sizer/`, `specs/037-indicator-screen/` |
| — | ATR-barrier model + add stack; all3k | tb arms FAIL; **cs_aro_all3k 114.17 = top binance.us book** (replicates on seed 2) | `research/tb_model/` |
| — | Composite / mixed sizers | cs_mix ties cs_aro; composite PASS for GBR and MLX | `research/cmp_sizer/`, `research/mix_sizer/`, `research/xmodel_sizer/` |
| — | Control sizer | PASS (PROVISIONAL) +8.5 pp; forward window −0.41 pp (inconsistent) | `research/control_sizer/` |
| — | ARO volume>0 retrain | No better (n.s.) | `research/aro_volume/` |
| 035 | New-input screen | No trained-in input beats the sizer bar | `research/new_inputs/`, `specs/035-new-input-screen/` |
| 034 | Label-type screen (8 labels) | All FAIL at S1 | `research/label_screen/`, `specs/034-label-type-screen/` |
| 033 | Width-relative label | All arms FAIL | `research/width_relative/`, `specs/033-width-relative-label/` |
| 032 | Candidate-only training | FAIL at S2 (−10 to −15 pp early) | `research/candidate_training/`, `specs/032-candidate-only-training/` |
| — | Model check: model ≈ band-width sort | A model-free width book matches all 4 NNNC books → width bar = w_free 57.37 | `research/model_calibration/` |
| 031 | Held-pair add | In-profit add ON by default for NNNC | `research/held_pair/`, `research/posadj/`, `specs/031-held-pair-dca/` |
| — | NNNC framework study; switches | Grace 24 h ADOPTED as NNNC default; switches not adopted | `research/nnnc_framework/`, `research/nnnc_switches/` |
| — | SimpleTrigger 24 h grace | Not adopted (one-trade-per-pair blocking) | `research/st_grace/` |
| 030 | Model naming by model key | DONE (byte-identical) | `specs/030-model-fingerprint-naming/` |
| 029 | NNNC / SimpleTrigger merge | DONE (byte-identical 15/15) | `specs/029-nnnc-simpletrigger-merge/` |
| 028 | Recovery-aware exits | C2 ATR take-profit ADOPTED (default-off switch `take_profit_atr_mult`) | `specs/028-recovery-aware-exits/` |
| 027 | Target-aware exits | Stopped at gate; nothing passed pre-declared rules | `research/exit_coupling/`, `docs/EXIT_AND_BACKTEST_MECHANICS.md`, `specs/027-target-aware-exits/` |
| 026 | Reversion regime gate | Not adopted (late worse than momentum alone); shared-wallet books best | `specs/026-reversion-regime-gate/` |
| 025 | Family coexistence | Nothing adopted; gbb's late loss is entry-side | `specs/025-family-coexistence/` |
| 024 | Trigger-family exits | BUILT (exact 15/15) | `specs/024-trigger-family-exits/` |
| 023 | SimpleTrigger | BUILT; model z = +6.55 vs twin (PROVISIONAL) | `specs/023-simple-trigger-family/` |

Studies before 023 (features 001–022, GANs, the classifier study) are in `specs/001-*`…`specs/022-*` and the docs
folder (`GAN_SCORECARD.md`, `HYPERPARAMETER_STUDY.md`, `REBUILD_RESULTS_2026_09.md`).
