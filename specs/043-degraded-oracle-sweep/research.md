# Research: Degraded-Oracle Sweep (043)

Phase 0 decisions. Each has a Decision, its Rationale, and the Alternatives considered. Facts were
checked against the code on 2026-11-08.

## R0. Feasibility measured before planning (Constitution VII)

One plain freqtrade backtest of the current `Ichimoku` on `config_wf.json`, 2023-01-01 → 2026-09-07
(fees from the exchange, no slippage): **2,178 trades, −7.15% total, 65.1% win rate, max DD 12.8%,
average hold 9 h 15 m**. This is the baseline's full-span total, seen during planning. No oracle
result existed when the rule (R9) was written; `preregistration.json` records this.

**Decision**: Proceed. At ~590 trades/yr the sweep can resolve level-to-level differences of a few
pp, and the baseline is negative after fees, which leaves room for the confirmation bit to matter.

## R1. Where the oracle hooks in

**Decision**: A generic `LeakOracleMixin` in `utils/LeakOracle.py`, placed first in the MRO. It
overrides `populate_entry_trend`: it calls `super()`, takes the candidate mask (`enter_long == 1`), and
in oracle modes clears `enter_long` on candidates whose oracle bit is 0. In off mode it returns the
frame untouched and does no other work.

**Rationale**: Candidates are then exactly "every non-oracle entry condition holds": the strategy's
signal, its TREND/regime filters, the mandatory volume/rvol checks and the quality guards, all from
`BaseStrategy.populate_entry_trend`. ANDing after the fact equals adding the condition to the list,
and the candidate set is the same in every mode, so all levels thin one fixed set. The pattern
already exists here: `utils/LabelOracle.py` (`LabelOracleMixin`) is a lookahead ceiling mixin.
`utils/` is not `Framework/`, and the mixin has no strategy-specific code.

**Alternatives**: (a) A condition appended inside `BaseStrategy.populate_entry_trend`. Rejected:
it changes Framework/ for an instrument, and every strategy pays for it. (b) Editing
`Ichimoku.get_entry_signals`. Rejected: not reusable, and it would risk the byte-identical default.

## R2. Registering a leaked signal

**Decision**: A module-level registry in `utils/LeakOracle.py`:
`register_leaked_signal(name, value_fn, horizon)`. `value_fn(strategy, dataframe) -> pd.Series` returns
the continuous future value, whose sign is the confirmation bit. `horizon` is an int or the name of a
strategy parameter (e.g. `"entry_chikou_period"`), read at run time. A strategy names its signal with
the class attribute `LEAK_SIGNAL`. Ichimoku registers in `SimpleStrategies/Ichimoku_LO.py`:
`value = close.shift(-N) / close - 1`, `N = entry_chikou_period` (default 26).

**Rationale**: The registry mirrors the trigger registry of SimpleTrigger (`register_trigger`), so
registration happens in the strategy file and the framework stays strategy-agnostic. A continuous
value, not a bit, is needed for the magnitude-aware noise (R4).

**Ties**: value == 0 gives bit 0 ("not higher", spec Edge Cases). The last N rows have NaN value.
They are not eligible in oracle modes and are counted.

## R3. Oracle configuration and fail-loud safety

**Decision**: Class attribute `LEAK_ORACLE = {"mode": "off"}` by default. Other modes:
`{"mode": "perfect"}`, `{"mode": "flip", "p": float, "seed": int}`,
`{"mode": "magnitude", "k": float, "seed": int}`,
`{"mode": "replay", "file": str}`. Replay reads a feather of (pair, date, bit) that a causal predictor
produced out of sample (R7), and confirms candidates whose bit is 1. A candidate missing from the
file is not entered, and the count is reported. Replay is the FR-014 check that a real predictor's
P&L matches what the curve predicts at its BA. It uses the same safety rules: a replay file comes from
labelled history, so the mode is refused outside backtest like any other. The mixin's `__init__` (from `config["runmode"]`), `bot_start` and `populate_entry_trend` raise `LeakOracleRefused` when
the mode is not off and `self.dp.runmode.value` is not in the allowlist `{"backtest", "hyperopt"}`.
`populate_entry_trend` repeats the check, as a second guard against a path that skips `bot_start`.
An unknown mode, a missing registered signal, or an out-of-range parameter also raises. Off mode never
raises, so a strategy that only carries the mixin stays runnable live.

The allowlist is checked by test against freqtrade's `RunMode` values. It is widened to include
`lookahead-analysis`'s run mode only if R8's control run needs it; T-tasks record which mode that is.

**Rationale**: Spec FR-003. **Amended at implementation (2026-11-08):** raising in `bot_start` alone
does NOT stop freqtrade. `ft_bot_start` runs it inside `strategy_safe_wrapper`, which logs the
exception and carries on, and a dry-run of the perfect arm kept running. Raising in `__init__` aborts
strategy resolution, so the bot exits at startup (exit 1, verified in instrument.json `refusal`). The
later checks remain as further guards.

**Arms as classes**: each (mode, level, seed) is a tiny generated subclass in
`SimpleStrategies/Ichimoku_LO_<tag>.py`. Its header says GENERATED, and the files are gitignored. One
file per class, because `evaluation/fingerprint.strategy_file` and `regime/run_arm.strategy_group`
resolve a class to `<dir>/<name>.py`. run_folds writes its fold classes the same way.

**Alternatives**: an environment variable (invisible in run records; rejected); params JSON
(`no_model` derive takes no params snapshot, so it would need more harness changes).

## R4. Noise models and their determinism

**Decision**:
- **flip(p)**: `bit' = bit XOR (u < p)`, with u ~ U(0,1).
- **magnitude(k)**: `bit' = (r + k·σ·z) > 0`, with z ~ N(0,1). σ is the causal trailing std of
  one-candle log returns over 48 candles, × √26. The noise then scales with the local volatility
  regime. (Amended at implementation, 2026-11-08: the first draft used a 2,880-candle window of
  26-candle returns, which a fold backtest cannot warm up. Its dataframe starts only
  `startup_candle_count` = 64 candles before the test range, so σ would have been NaN for each fold's
  first days and different from the census. A 48-candle window is fully inside the startup, so a
  bar's σ is identical in every window and in the census.)
- **u, z per bar** are pure functions of (seed, pair, bar timestamp), computed with a vectorised
  splitmix64 hash (z by Box-Muller from two hash streams). A bar gets the same noise in every fold
  window, with or without startup candles, and in the offline recomputation.

**Rationale**: The spec asks for flips and a magnitude-aware model (FR-006). Per-bar hashing removes
any dependence on dataframe length or order, so reproducibility (FR-007) and fold consistency hold by
construction. They are testable without freqtrade.

**Alternatives**: `np.random.default_rng(seed)` over the frame. Rejected: the draws shift with the
frame's start, so the same bar gets different noise in different folds.

## R5. Skill units and calibration

**Decision**: Skill = **balanced accuracy (BA)** of the bit on candidate bars, which equals the ROC
AUC of a binary score. Plain accuracy and precision (P[bit=1 | bit'=1]) are also reported. The x-axis
of every curve is the realised seed-mean BA per era, never the nominal level.

Grid (nominal BA): 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, plus perfect (1.0).
- flip: p = 1 − BA (exact for BA in expectation, whatever the class balance), p ∈ {0.50, 0.45, 0.40,
  0.35, 0.30, 0.20, 0.10}.
- magnitude: k is calibrated per nominal BA ∈ {0.55, 0.60, 0.65, 0.70, 0.80, 0.90}. Bisection on the
  census candidates (R6), all eras pooled, written to `calibration.json` before the sweep. BA 0.50 is
  shared with flip p=0.5 (both are pure coin flips).

Seeds: 5 per degraded level (FR-007). Arm count: 7×5 flip + 6×5 magnitude + perfect + off = 67,
plus 1 replay arm (logistic) = 68.

**Rationale**: BA is the matching unit between a noisy oracle and a thresholded predictor, and it does
not depend on the candidates' class balance. Realised BA is measured because calibration is pooled
and eras differ.

## R6. Candidate census and sink

**Decision**: In oracle modes the mixin writes one feather per (class, pair, run) to
`user_data/data/leak_oracle/<Class>/<pair>__<first>__<last>.feather`. It holds candidate rows only:
date, r, bit, σ, u/z, oracle bit, plus a count of NaN-horizon rows. Off mode writes nothing. A
**census run**, one `Ichimoku_LO_perfect` backtest over 2021-03-01 → 2026-09-07, provides the
candidate set for calibration (R5) and for the predictors' training and test rows (R7).

**Rationale**: The candidate set is mode-independent (R1), so one long run serves every consumer. Fold
backtests' sinks are used to measure realised skill per arm and era, as a cross-check that the census
and the folds see the same candidates.

## R7. Achievable skill (Story 3)

**Decision**: Offline, in `research/leak_oracle/predictors.py`, on census candidate rows:
- **Features**: a causal set computed from OHLCV by `research/leak_oracle/features.py`. Lagged log
  returns (1, 4, 16, 26, 64, 96 candles), RSI 14, ADX 14, ATR%-of-close 14 and its 20-bar rolling
  mean (`atr_pct_roll`, 037's strongest single column), Bollinger width 20/2, Ichimoku lines over close
  (tenkan, kijun, span A, span B, cloud thickness, at the strategy's periods), log volume over its
  96-bar mean, 1 h close over 1 h EMA200. Every column must pass a truncation test before use.
  **This replaces the spec's original "037 indicator set" assumption** (spec updated). The 037
  tables are keyed to gbb candidates, not Ichimoku's. Rebuilding them for this candidate set costs
  ~10 h, and 037's result (atr_pct_roll leads) is already represented.
- **logistic** (primary, pre-registered): L2, C = 1.0, standardised on the training span only. Anchored
  walk-forward per test window: train on candidates dated before test_start − 26 candles.
- **ar26 / holt26** (038's best trend forecasters): 038's `stat_tier._path` on the trailing 64 log
  closes. The bit is (forecast 26-candle log return > 0). No training.
- **null control**: logistic on block-permuted training labels. Its BA CI must contain 0.5, or no
  achievable-skill result is reported (FR-010).
- **Uncertainty**: day-block bootstrap (96-candle blocks ≥ N = 26), 2,000 resamples, 95% CI.
- **Error shape** (diagnostic): the share of a predictor's errors in the small-|r| tercile, against the
  same share for each noise model at matched BA. This shows which noise model resembles the
  predictor.

**Alternatives**: HGB/LightGBM (038 found it no better than Holt; out of scope here). The
Ridge/logistic choice follows the user's "even just Ridge".

## R8. Causality and the harness preflight

**Decision**:
1. `evaluation/run_folds.py` preflight: a `no_model` base with no `TRIGGER_NAME`/`TRIGGERS` is refused
   today. Add one narrow branch. If the class carries `LEAK_SIGNAL` (inherits `LeakOracleMixin`), the
   trigger check is replaced by a printed declaration ("LEAK ORACLE ARM: mode=…, deliberately
   non-causal"), and the record gains `oracle_arm: {...}`. Every other class behaves exactly as
   before. A test covers both paths.
2. End-to-end causality (Constitution V): freqtrade `lookahead-analysis` on `Ichimoku_LO` (off) must
   report no bias. On `Ichimoku_LO_perfect` it must report bias (planted control). Both are recorded
   in `causality.json`.

**Rationale**: The trigger preflight exists to stop non-causal trades. An oracle arm is non-causal by
declaration, so the honest fix is to declare it, not to bypass the check silently.

## R9. Evaluation geometry, costs and the decision rule (pre-registered in `preregistration.json`)

- **Eras**: E0 = 2022-01-01 → 2023-01-01, a single window and the distant era. Early = f00–f07,
  late = f08–f14, the windows of `plan_st_g24_rev_pw.json`. Ichimoku needs no training, so E0 is a
  real era, not a selection window. XRP has no data 2021-01 → 2023-07 and drops out of E0.
- **Costs**: freqtrade applies the exchange fee (0.10%/side). Slippage is deducted per trade:
  `stake × 2 × s`, with s = 5 bp (verdict level, 30 bp round trip, as in 038) and 15 bp (sensitivity).
- **Per era e, noise model m, level L** (5 seeds): L **passes** if (i) the seed-mean of
  (net_L − net_off) > 0 with at least 4 of 5 seeds > 0, and (ii) the seed-mean net_L > 0 with at least
  4 of 5 seeds > 0. Perfect has one seed and passes on its sign alone.
- **Break-even B(e, m)** = the realised BA of the lowest level from which every higher level passes.
  If no level passes, B = "none".
- **Governing model**: magnitude. flip is reported as the pessimistic bound.
- **Achievable A(e, p)** = predictor p's BA on era e's candidates, with its CI.
- **Verdict**: **BUILD** if one predictor has A ≥ B(e, magnitude) at its point estimate in all three
  eras. **DON'T BUILD** if every predictor, in some era, has a CI upper bound < B, or if B = "none" in
  any era. **INCONCLUSIVE** otherwise, or if any era has < 300 candidate rows. Gap = B − max_p A,
  per era.
- **Instrument checks, read before any mid-level result** (SC-003/SC-004): perfect has realised BA =
  1.0 and a trade set different from off. flip p=0.5 has realised BA within 0.5 ± 0.02, and its net
  profit *per trade* is within the seed spread of off's. That shows noise independent of outcome.
- **Replay check (FR-014, descriptive, not part of the verdict)**: logistic's out-of-sample bits as an
  arm. It reports realised net P&L per era against the magnitude curve's seed-mean P&L, linearly
  interpolated at logistic's realised BA. A difference larger than 2 seed-SE is flagged in the report
  as "BA-to-P&L mapping does not hold for this predictor", with the error-shape diagnostic beside it.
- **Amendment 1 (2026-11-08, `research/leak_oracle/preregistration_amend1.json`, committed before any
  mid-level arm ran)**: the flip-0.5 per-trade tolerance "within ±2 seed-SE of off" failed in the early
  era. Its SE (spread across 5 seeds that thin ONE shared candidate set) ignored trade sampling noise,
  about 0.6 USDT/trade against a seed SE of about 0.05. The noise was confirmed independent of
  outcome (corr(u, r) = 0.0095). Replaced by "the day-block bootstrap 95% CI of (flip-0.5 − off)
  net/trade contains 0". Nothing else in the rule changed.
- The rule file is committed before the FIRST oracle backtest of any kind (liveness, census, sweep).
  The k values live in `calibration.json`, which is derived later and pinned by sha in the generated
  arms. `verdict.py` refuses to run if `preregistration.json`
  has uncommitted changes or a commit newer than any result file (same mechanism as 038's
  `common.refuse_unless_registered`).

## R10. Cost of the sweep

Measure the per-arm time on the off and perfect arms first. A SimpleTrigger plan took 3.3 min for 15
folds. With E0 that's ≈ 4 min per arm × 67 ≈ 4.5 h, run as one sequential background chain (one job
at a time; memory `feedback_one_trainer_at_a_time`). The live dry-runs (pids 2661 and 41849) are never
touched.

## R11. Reuse (Story 5)

**Decision**: Prove reuse with `SimpleStrategies/Ehlers_Ichimoku_LO.py`, which registers the same
Chikou leak for `Ehlers_Ichimoku` (whose `chikou_span` column 037 flagged), plus a unit test with a
synthetic strategy-like object. Only an off/perfect smoke over one fold is run. A full Ehlers sweep is
out of scope.
