# Research: Width-Expansion Oracle on the gbb Width Book

Decisions for the plan. Evidence gathered 2026-11-09.

## R0 — Feasibility facts (read before the pre-registration)

- `NNNC_W_FREE` over 15 folds (`results_w_free_seed1.json`): 3.2 min, 981 trades (per fold 5–263;
  f11 263, f10 5). The 2022 quarters on the Y22 ARO weights (`y22cs_aro_rv`, same entries, sizer
  differs): 1.1 min, 876 trades. So one arm (15 folds + 4 quarters) takes ≈ 4.5 min, and the 043 grid
  (68 arms) takes ≈ 5 h. No P&L of any oracle arm exists.
- Bollinger window = 20 bars (`utils/DataframePopulator.py`), N = 24 > 20: no overlap.
- NNNC reads 15m data only, so the 1 h/4 h backfill (2026-11-08) does not touch it.

## R1 — Where the study code lives

**Decision**: a new package `research/width_oracle/` that imports 043's generic pieces
(`LeakOracle`, `calibrate.balanced_accuracy`/`solve`, `verdict.level_stats`/`passes`/`break_even`/
`per_trade` logic, `cells.skill`/`max_dd`, `predictors.day_block_permute`) and writes its own
study-specific modules (paths and eras, plan building, census, predictors).

**Rationale**: 043's modules hard-wire Ichimoku (SimpleStrategies family, no-model plans, a single
365-day E0 fold, the Chikou feature set and the AR/Holt price forecasters). Generalising them in place
would touch a finished, committed study whose numbers must stay reproducible. Importing the generic
functions keeps one implementation of the rule.

**Alternatives**: a third `LO_VARIANT` (rejected: the variant switch only swaps a base class; here plans,
eras, census and predictors all differ); copying 043 (rejected: two copies of the verdict rule).

## R2 — The census without reading any oracle P&L

**Decision**: add a generic `census` mode to `LeakOracleMixin`: it computes and sinks the leaked value
for every candidate, exactly as the other modes do, but blocks nothing, so its trades must equal `off`'s.
k = exp(median r) over the census, where the census arm runs with k = 1 (r = log ratio).

**Rationale**: k must be fixed before any oracle backtest, and the candidates differ per fold (per-fold
model classes and cuts), so there is no single long backtest to take them from (043 used one long
perfect-arm backtest, whose P&L was unread). A census mode reads no oracle P&L by construction and adds
a free liveness check (census trades == off trades). It is generic: any study can use it.

**Alternatives**: a perfect arm with k = 1 as the census (rejected: an oracle P&L would exist before k);
an offline entry table from `research/nnnc_framework/signals` (rejected: it re-implements the entry and
would need its own fidelity check).

## R3 — The leaked value and its noise scale

**Decision**: `r = log(bb_width[t+24] / bb_width[t]) − log(K)`, K the arm class's `WIDTH_EXPANSION_K`
(1.0 for the census, k for every other arm); bit = r > 0. Register it with a new optional
`sigma_fn` argument: `register_leaked_signal(name, value_fn, horizon, sigma_fn=None)`. When None, the
sigma stays 043's `trailing_sigma(close, horizon)` (043 unchanged); this study passes a constant 1.0.

**Rationale**: magnitude noise is `r + k·σ·z`. 043's σ scales a *price* return; the log width ratio is
already scale-free, so a constant σ gives the intended shape (errors concentrated on small |r|), and
the calibration finds k per nominal BA regardless of σ's units. A constant also needs no warm-up.

**Alternatives**: trailing std of past 24-bar log width ratios (rejected: 92 warm-up bars, more than
the 64 startup candles, and it adds vol-of-vol heteroscedasticity nobody asked for).

## R4 — Model keys and no retraining

**Decision**: the mixin declares `MODEL_KEY_IGNORED = ("LEAK_SIGNAL", "LEAK_ORACLE", "LEAK_SINK_DIR")`,
and the width-oracle strategy declares `WIDTH_EXPANSION_K` ignored. Plan building asserts
`key_of(arm class) == key_of("NNNC_W_FREE")` (`research/nnmt/build_arms.key_of`, as `width_free.build`
does). Plans carry `model_source`, so `run_folds` refuses (never trains) a fold whose weights are
missing. After each run, every fold record's `model_key.hash` must equal the reference record's
(`w_free_fNN`, `y22cs_aro_rv_fNN`).

## R5 — Plans and the 2022 era

**Decision**: walk-forward arm plans are copies of `plan_w_free.json` (same windows, thresholds and
params snapshot) with `base_strategy` = the arm class, fold classes `{arm}_fNN`, arm tags `wx_{tag}_fNN`
and `model_source` = `plan_w_free.json`. E0 plans are copies of `plan_y22cs_aro_rv.json` (4 quarters,
the Y22 ARO weights, its thresholds) on a committed `NNNC_W_FREE_Y22` = `NNNC_W_FREE` plus
`WIDTH_CUTS["20230102-20260907"] = f14's cut`, the precedent of `NNNC_CS_ARO_Y22`.
Era ids: E0 = `y22_f00..f03`, early = f00–f07, late = f08–f14. The E0 plan keeps `y22cs_aro_rv`'s
threshold (0.762, picked for the cs_aro sizer on the same model); the width book's entries do not use the
model threshold, and it is identical in every arm, so off/perfect stay paired (caveat, recorded).

**Rationale**: copying makes windows identical by construction; it is how `plan_w_free` itself was built.

## R6 — Gate first

**Decision**: arms in order: census → off → perfect, then the gate. The gate passes iff, in every era,
perfect net5 > 0 and perfect net5 > off net5 (043's single-run pass rule). Fail → verdict
DONT_BUILD_NO_CEILING and stop. The report also gives per-trade net and trade counts (the bit halves
candidates, so total net can fall while per-trade net rises; that is reported, not judged).

## R7 — Ladder (only if the gate passes)

**Decision**: 043's grid and rule verbatim (flip p 0.50…0.10, magnitude nominal BA 0.55…0.90, seeds
1–5, amendment 1's day-block per-trade check). Calibration = 043's bisection on the census.

## R8 — Predictors (only if the gate passes; pre-registered now)

**Decision**, all walk-forward per window, training candidates dated < test_start − 24 bars, threshold
0.5 on probability or 0 on a forecast log ratio vs log k:
- **persistence** (baseline): logistic on two features: `log(bw_t / bw_{t−24})` (recent trend) and
  `log(bw_t / mean(bw over 480 bars))` (level vs its 5-day mean).
- **har**: OLS of the realised `log(bw_{t+24}/bw_t)` on log realised vol over 1, 4, 24, 96 and 672 bars
  (each minus log bw_t); bit = prediction > log k. (HAR rather than GARCH: per-pair GARCH on 15m bars
  was already shown in 2026-11-07 to be about level with a 24 h rolling measure, and HAR is linear and fast.)
- **logistic**: on the persistence features + the HAR regressors + RSI, ADX, ATR%, atr_pct_roll, volume
  relative, lagged returns (1, 4, 16, 24, 96), guard_metric (all causal, truncation-tested).
- **null**: logistic on day-block-permuted training labels; its BA CI must contain 0.5 in every era.
- Each non-persistence predictor reports BA − persistence BA with a paired day-block CI.

## R9 — Verdict

**Decision**: 043's rule with two additions from the spec (FR-011): a failed gate is
DONT_BUILD_NO_CEILING; a non-persistence predictor counts toward BUILD only if its BA − persistence
CI lower bound > 0 in every era. Refusals: rule commit after any result, any cell with missing windows,
null failed, a fold's model key ≠ the reference.

## R10 — Traps carried over from 043

- `run_folds` skips folds with a successful record `regime/arms/{arm_tag}_{FOLD}.json`: arm tags are new
  (`wx_*`), and a re-run moves records aside first.
- A network outage makes backtests exit rc 2 while the sweep logs rc 0: the sweep marks a plan failed
  unless `DONE n/n`, and cells/verdict refuse missing windows.
- `--backtest-filename` is ignored by freqtrade; `run_arm` reads `.last_result.json` (unchanged).
