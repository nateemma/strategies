# Research: Forward-label discovery and value screen (059)

Each decision: what was chosen, why, what else was considered.

## R1. Where the code lives and what it reuses

- **Decision**: new package `research/fld/` (forward-label discovery). Reuse, never copy:
  - `research/flh/inputs.py` `Provider` / input cache for strategy-built input sets (aro24, raw8, raw8_xa, and new
    entries for both32, raw16, 035 sets) and its `causal_check`;
  - `research/model_check/core/stats.py` (`Days`, `score_ci`, paired `against=`, `decile_table`) for every CI;
  - `research/flh/cells.fold_plan` and `research/flh/preregistration.json` `default_eras` for folds and eras;
  - `research/burst_sizer/instrument.trades` for the w_free width-book trade list (as 053 did);
  - 045 / 049 / 050 / 051 / 053 builders for their input tables (R4).
- **Why**: 057/058 already carry the validated folds, purge, eras and statistics; a screen whose numbers cannot be
  compared with the 057 cards and 058 cells would be a third instrument.
- **Alternatives**: extend `research/flh` (rejected: flh is a GPU trainer; 059 is CPU-only and its unit is a label ×
  input set, not an architecture cell); a notebook (rejected: not reusable, not resumable).

## R2. Future-path statistics (FR-001–003)

- **Decision**: per pair and bar t, from bars t+1 … t+h only, reference close[t] (entries at open[t+1] where a trade
  is implied): `ret_h` = log(close[t+h]/close[t]) for h ∈ {1, 2, 4, 8, 16, 32, 48, 96}; `mfe_h`, `mae_h` (largest
  rise / fall of close over the window, relative to close[t]) and `rv_h` (std of 1-bar log returns over the window),
  `rng_h` (log max high / min low) for h ∈ {8, 16, 48, 96}; `bfirst_h_k` (+1 / −1 / 0 for which of ±k·σ_t is touched
  first, σ_t = trailing 96-bar return std, k ∈ {1, 2}) for h ∈ {16, 48}; `xs_rank_h` (cross-sectional percentile
  of ret_h among pairs present, ≥ 6 pairs) and `mkt_rel_h` ((ret_h − median ret_h) / σ_t) for h ∈ {8, 16, 48}.
  The trailing σ_t used for scaling is the ONLY past quantity and is declared as such (it scales thresholds; it is
  a present-state input, exactly as an ATR stop is).
- **Leak check**: perturb bar k (OHLCV ×1.05 / volume ×2+1) on one pair; a statistic at t may change only for
  t ∈ [k − h, k − 1] plus, for σ-scaled ones, the declared trailing window; the check is run per statistic per
  build and recorded; failing statistics are refused (058 audit method, `research/flh/audit_labels.py`).
- **Gaps**: a window that contains a filled (zero-volume) bar from a data gap is unknown; relistings (XRP 2023-07)
  are covered by the same rule.
- **Alternatives**: a dense 1 … 96 return grid (rejected: 96 highly collinear columns add nothing to CCA that 8
  log-spaced horizons do not, and inflate cost).

## R3. Label proposal (FR-008–011)

- **Decision**: ridge-regularised canonical correlation analysis between the standardised input block X (current
  bar + trailing summaries, R4) and the standardised future block Y (R2), fitted per fold on training rows (stride
  8, purged by 96 bars from the test start), λ fixed in the pre-registration (λ_x = λ_y = 0.1 × trace / p); the k = 4
  leading pairs are kept. Out of sample: the canonical score on test rows, u = Xa and v = Yb with the training
  weights; strength = corr(u, v) per era, 95% day-block CI; return relation = corr(u, ret_48) with CI.
  - **Volatility-partialled run**: regress Y on the declared volatility block V = {rv_h, rng_h, |ret_h|} with
    training-span OLS, take residuals, repeat. A combination "beyond volatility" must be above chance in both eras
    on residual Y.
  - **Fold alignment**: canonical directions are sign- and rotation-ambiguous across folds; loadings are reported
    per fold and aligned to f02's by maximum absolute correlation (Procrustes on the 4 pairs), and the report shows
    the loadings' fold-to-fold stability.
  - **Controls** (run before any real result is read): positive = the real input block plus one planted column
    x_t = 0.2 · z(mkt_rel_16[t]) + N(0, 1), a deliberately leaky column that exists only in the control run; the
    proposal must find a pair loading on mkt_rel_16 with CI above chance in both eras. Null = Y shuffled against X
    in whole-day blocks within each fold; every pair's strength must come out at chance.
- **Why CCA**: it answers directly "which combination of future statistics is most predictable from these inputs",
  is linear (so it is a lower bound on predictability, the right side to err on for a screen), and is fast. Reduced-
  rank regression gives the same subspace up to weighting; kept as the documented alternative, not run.
- **Alternatives**: mutual-information search (rejected: noisy in high dimension, no CI machinery); a neural "most
  predictable label" learner (rejected: GPU, and 057/058 show nets do not beat trees on these inputs).
- **From combinations to labels**: each leading combination v = Yb on the volatility-partialled run (and the raw
  run's leading non-volatility pair if any, chosen on the EARLY era only and recorded in the early verdict file)
  becomes a proposed label by tercile split of its training-span
  distribution (top = 2, bottom = 0, middle = 1), screened like grid labels on its own input set and on the price-only
  baseline. Pre-registered: the construction rule, not the label's identity (FR-012).

## R4. Input sets (FR-004–007, FR-019)

| set | source | columns | coverage |
|---|---|---|---|
| `aro24` | flh cache (NNNC_A_Raw_Open frame) | 24 | full |
| `raw8` | flh cache (GBR raw8) | 8 | full |
| `raw8_xa` | flh cache (raw8 + mt2dxa 26) | 34 | full |
| `both32` | Provider(NNNC_NI_B32) frame | 32 | full |
| `raw16` | Provider(tgt_raw16 NNPredict class) frame | 16 | full |
| `ni_ms_vr`, `ni_ms_bv`, `ni_of_trg` | data/new_inputs cache (035), each with aro24 | 24 + set | 035 coverage.json |
| `ind045` | 045 indicator library values (research/indicator_voi columns), causal | ~100; de-duplicated per fold (|ρ| > 0.95 on that fold's training rows) | full |
| `sf049` | utils/StateFilters rolling outputs (049 library) | declared | full |
| `dmd050` | utils/KoopmanDMD online outputs (050) | declared | full |
| `np051` | research/nonprice_gate regime table (daily, forward-filled with a one-day publication lag) | 12 | 2021–26, L6 excluded |
| `depth053` | research/depth_gate features (UM bookDepth) | D1–D4 + raw | 2023-01-01 → 2026-09-07 (f02 training < 50% covered: expect early = f04, f06 only) |

- **Trailing summaries** (FR-007): for each input column c, the current value plus mean and change (c_t − c_{t−w+1})
  over w ∈ {16, 64, 256}, i.e. four values per column; sets above 40 columns (ind045) summarise only their first 8
  principal components; both the de-duplication and the PCA are fitted per fold on that fold's training rows only
  (Constitution XI: feature selection and projections are per-fold fits).
- **Causality**: every set passes the flh perturbation check before use (FR-005); daily non-price data are lagged by
  one publication day before forward fill and the check is run on the lagged table.
- **Coverage**: a fold is covered by a set iff the set has ≥ 80% of the fold's test bars and ≥ 50% of its training
  bars; uncovered folds are reported, never scored. Comparisons with price-only inputs (FR-019) restrict BOTH to
  the bars the narrower set covers, train and test.
- **Why the 13**: these are every input family the project has trained or screened on (aro24, raw8, raw8_xa,
  both32, raw16, 035's three, 045, 049, 050) plus the two non-price sources held with history (051, 053). Live-only
  data (036 recording) are excluded: no history.

## R5. Achievable skill (FR-013–014)

- **Decision**: per cell and fold, two learners on identical rows:
  - linear: logistic regression (classes, L2, C = 1) or ridge (continuous), on per-fold RobustScaler-standardised
    inputs;
  - tree: HistGradientBoosting (max_iter 200, max_depth 3, lr 0.05, the 057 baseline), unscaled.
  Training rows: stride 4, label known, t + h < test start (purge), volume > 0. Test rows: every bar of the fold's
  test span with a known label. Folds: the 058 screen folds (f02, f04, f06 early; f08, f11, f14 late).
  Metrics: own-label AUC (buy vs rest for 3-class labels; the positive class for binary; rank correlation for
  continuous), return AUC (score vs realised ret_h > 0), per era with day-block CIs; top-decile net bp (057
  `decile_table`, cost 10 bp) for direction labels.
- **Selection discipline**: the early-era table is written and committed first; the late-era evaluation is a
  separate command that refuses to run unless the early table's commit exists (FR-014).
- **Why two learners and no nets**: 057/058 show nets tie or trail trees on these inputs; the screen needs a cheap,
  stable lower bound. A feasible label is handed to the 058 harness for architecture work.

## R6. Required skill (FR-015–017)

- **Decision: AUC-matched degraded oracle**, offline and long-only (spot; binanceus has no shorts). For a label y =
  1[BUY] (sell and hold bars are 0; the same BUY-vs-rest target the learners are scored on), build the
  degraded score s = d · y + ε, ε ~ N(0, 1), so the score's AUC against y is Φ(d / √2); sweep the target AUC over
  {0.50, 0.52, …, 0.70, 0.75, 0.80, 0.90, 1.0} with 20 seeds each. Value of a score:
  - **direction labels (entry use)**: per pair, take the top-q bars by s (q = the label's training-span positive
    share, capped at 10%), one position at a time per pair (non-overlapping: the next entry only after the previous
    exit), enter at open[t+1], exit at the label's own horizon or barrier, net = gross − 10 bp on ABSOLUTE return;
    value = mean net bp per trade and trades per day; market-relative / cross-sectional labels additionally report the
    traded bars' mean market-relative return (what the label predicts) beside the absolute value; break-even AUC = the interpolated AUC where mean net crosses 0 (CI from seeds ×
    day blocks).
  - **volatility labels (filter / sizer use)**: on the w_free trade list (the width book, 044/056 precedent), keep
    or double-stake trades whose entry-bar score is in the top half; value = paired difference in per-trade net
    against the same book with a random keep/double of the same share (placebo, 20 seeds); break-even AUC = where
    the difference crosses 0.
  - perfect-knowledge value ≤ 0 → `no ceiling`; fewer than 200 events in either era → `insufficient events`.
- **Same units on both sides**: achievable skill is an AUC (R5) and required skill is an AUC, so the verdict
  compares like with like. The oracle's errors are random, while a real learner's are not; the report therefore also
  shows each cell's realised top-decile net (direction) or realised filter value (volatility) from the learner's own
  scores, so a cell whose realised value disagrees with the AUC comparison is visible.
- **Why not 043's freqtrade sweep**: it backtests each noise level through run_folds (hours per label, and not
  CPU-light). The offline valuation follows the same idea at seconds per label; any label it calls feasible still
  needs a freqtrade-backed arm (Constitution III / V).
- **Alternatives**: balanced-accuracy noise as in 043 (rejected: BA at a fixed threshold is not comparable with the
  AUC the learners report); rules sandbox valuation (rejected for the screen: the sandbox refuses look-ahead rules
  by design, and it values gates on model books, not new entry signals; it remains the confirmation route for
  volatility labels that pass).

## R7. Label grid (FR-012)

- **Decision**: committed `research/fld/preregistration.json` before any result:
  - direction kinds: `dir_abs` (ret_h > 0 vs < 0, hold the middle 20%), `dir_vs_k` (ret_h > k·σ_t·√h vs < −k·σ_t·√h,
    k ∈ {0.5, 1}), `dir_mkt` (mkt_rel_h > 0.5 vs < −0.5), `dir_xs` (xs_rank_h top vs bottom tercile),
    `bfirst_k` (up-first vs down-first, k ∈ {1, 2});
  - volatility kinds: `vol_up` (rv_h / σ_t > 1.25 vs < 0.8), `range_hit` (rng_h > 2·σ_t·√h vs not);
  - horizons h ∈ {8, 16, 48, 96} (bfirst only 16, 48; xs/mkt only 8, 16, 48);
  - states: `all` for every kind; `low_bbw` (pair's bb_width in its trailing 30-day bottom tercile) and `burst`
    (dymi_period < 14, the 045/046 state) for direction kinds at h ∈ {16, 48};
  - plus up to 4 CCA-proposed labels per input set (R3 rule).
  Count: 32 unconditional + 28 conditional = 60 grid labels (+ ≤ 4 per set proposed) × 13 sets ≈ 830 cells.
- **Multiple testing**: Holm–Bonferroni across all cells on the early-era one-sided test "achievable AUC −
  break-even AUC > 0" (bootstrap p-value from the day-block draws, paired); family-wise α = 0.05. Late era:
  confirmation only (achievable point estimate ≥ break-even AND the learner's realised value > 0; FR-018), no
  further correction.
- **Why Holm, not Romano–Wolf**: the cells are strongly dependent (same bars, overlapping labels), which makes Holm
  conservative; conservative is the right side for a screen whose output is "worth a harness cell". Romano–Wolf is
  documented as the alternative if Holm leaves nothing and the user wants a less conservative read.

## R8. Compute and operation (FR-021–022)

- Rows: 10 pairs × ~190k bars; stride-4 training ≈ 300–450k rows per fold; HGB 200 iterations on ≤ 200 columns ≈
  10–30 s per fit with 2 threads. 830 cells × 6 folds × 2 learners ≈ 10k fits ≈ 40–80 CPU-hours → within SC-006's 3
  days. CCA: 13 sets × 6 folds × 2 runs, seconds each. Oracle sweep: per label, not per set (60 + proposed), minutes.
- **Light**: `OMP_NUM_THREADS=2`, `nice -n 10`, HGB `max_iter` fixed (no early stopping search); memory bounded by
  float32 frames and per-fold row sampling; a run aborts cleanly if free memory < 8 GB (the GPU job comes first).
  The one-heavy-job rule applies to GPU trainers; 059 is the declared light CPU companion and checks the 057
  `busy()` list only to avoid running beside another CPU study.
- **Cache / resume**: future statistics and input tables cached per (set, code hash); a cell's result file is keyed
  by (label, set, learner, fold, code hash); the runner skips complete cells (058 pattern).

## R9. What is out of scope

- New data downloads (FR / Assumptions): sources without held history are reported as excluded.
- Architecture search: feasible labels go to the 058 harness.
- Freqtrade arms: a feasible label is a candidate; arms follow the experiment workflow gates.
