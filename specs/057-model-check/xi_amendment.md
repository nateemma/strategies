# RATIFIED 2026-11-17 (user: "do 3"): Constitution XI amendment, 1.1.0 -> 1.2.0 (MINOR)

Evidence: 057 M1 (`research/model_check/scaler_shift.json`) and M2 (`research/model_check/verdict_scaler.json`,
pre-registered in `preregistration_scaler.json`, verdict IMMATERIAL). Ratify only on the user's explicit approval.

## Proposed text (replaces XI's second paragraph)

A cached scaler MUST NOT be reused for a fold whose evaluation window lies inside the span that scaler was fitted
on, EXCEPT a **fixed input scaler**: a per-column affine map (centre and scale only) fitted on input features alone
(never on labels or anything derived from them), applied identically in training, backtest and live, whose fit span
and file hash are recorded in every model manifest that uses it. A fixed input scaler may be shared across folds.
Everything else that is fitted — class weights, target scaling, feature selection or importance ranking, PCA or other
learned projections, and generative augmentation — MUST still be fitted per fold on the training split only.

Recorded evidence: NNPredict's shared RobustScaler covers 6 of 24 inputs; refitting it per fold moves centres by at
most 0.018 training-span IQR (f03–f14; 0.07–0.17 on the shortest-history folds f00–f02) and scales by 3–8%; on f08 a
retrain with a per-fold scaler predicted almost identically (rank correlation 0.98; rank IC vs the realised 16-bar
return 0.032 vs 0.035, difference CI [−0.010, +0.003]) and its stake-150 book differed by −43 net5 (CI [−172, +54]).

## Follow-ups the amendment implies

- Record the fit span of `saved_data/main_scaler.pkl` (and any future fixed input scaler) in the manifest.
- Folds whose training history is shorter than the global scaler's are where the map differs most (f00–f02);
  057 cards flag them.
