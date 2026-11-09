# Leak oracle and degraded-oracle sweep (043)

Spec and design: `specs/043-degraded-oracle-sweep/`. The results are in [report.md](report.md).

**What it answers.** A strategy backtested well because one of its inputs looked ahead. How good would a
forecaster of that input have to be to keep the edge, and does any causal predictor get there? The
leaked value becomes a confirmation bit that is ANDed onto the strategy's final entries. The bit is
perfect, degraded to a chosen balanced accuracy (BA) by noise, or replayed from a real predictor. Each
level is backtested through the walk-forward harness.

## The instrument: `utils/LeakOracle.py`

Generic. It contains no strategy code. To use it on a new strategy `X` with a leaked column, put this in
`<family>/X_LO.py`:

```python
from utils.LeakOracle import LeakOracleMixin, register_leaked_signal

def future_value(strategy, df):          # continuous; bit = value > 0; NaN where unknown
    n = int(strategy.some_period.value)
    return df["close"].shift(-n) / df["close"] - 1

register_leaked_signal("x_leak", future_value, "some_period")   # horizon: int or param name

class X_LO(LeakOracleMixin, X):          # mixin FIRST
    LEAK_SIGNAL = "x_leak"
    LEAK_ORACLE = {"mode": "off"}        # off | perfect | flip(p, seed) | magnitude(k, seed) | replay(file)
```

Two working examples: `SimpleStrategies/Ichimoku_LO.py` and `SimpleStrategies/Ehlers_Ichimoku_LO.py`.

**Safety.** Every mode except off raises `LeakOracleRefused` while the strategy is **constructed**,
in any run mode other than backtest or hyperopt, so freqtrade exits before it trades. Construction is
the only place where a refusal stops the bot. freqtrade wraps `bot_start` in `strategy_safe_wrapper`,
which logs the exception and carries on. Off mode does no work at all and is byte-identical to the
base (2,178 / 2,178 trades).

**Noise** is a pure function of (seed, pair, bar timestamp), so a bar gets the same draw in every fold
window and in the census. Magnitude noise is `(r + k·σ·z) > 0`, with σ = std of one-candle log returns
over 48 candles × √N. The 48-candle window fits inside the 64 startup candles.

**Harness.** `evaluation/run_folds.py` admits a model-free class carrying `LEAK_SIGNAL`, prints
`LEAK ORACLE ARM`, and stamps `oracle_arm` in the results record. Every other model-free class still
needs a measured-causal trigger.

## Running the Ichimoku study

From `user_data/strategies`, with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m` before each
command. Run the sweep from the repo root with `~/.freqtrade_env` sourced.

| Step | Command |
|---|---|
| census (one perfect backtest 2021-03→2026-09, then) | `research.leak_oracle.census` |
| calibrate magnitude k | `research.leak_oracle.calibrate` |
| generate 66 arm classes + 136 plans (gitignored classes) | `research.leak_oracle.generate` |
| run arms, one job at a time | `research.leak_oracle.sweep --arms 'off,perfect,flip_p50_s*'` then `--arms all`, then `--arms replay_logistic` |
| achievable skill + replay file | `research.leak_oracle.predictors` |
| score | `research.leak_oracle.cells`, then `verdict`, then `report` |

Quote arm lists that contain `*` (zsh globbing).

**Variant `nohtf`** (exploratory, `preregistration_nohtf.json`): the same study with Ichimoku's 1 h trend
filter off (`SimpleStrategies/Ichimoku_LO_nohtf.py`). Set `LO_VARIANT=nohtf` for every step. The census
backtest is `Ichimoku_LO_nohtf_perfect`. The outputs go to `plans_nohtf/`, `results_nohtf/`,
`sweep_log_nohtf.jsonl` and `report_nohtf.md`. The base calibration is reused.

## Where things live

| Item | Where | Committed |
|---|---|---|
| Rule (pre-registered) | `preregistration.json` | yes (before any oracle run) |
| k per BA | `calibration.json` | yes |
| Instrument checks | `instrument.json`, `causality.json` | yes |
| Plans | `plans/` | yes |
| Results | `results/*.json`, `report.md` | yes |
| Sinks, census, replay bits, exports | `user_data/data/leak_oracle/` | no |
| Generated arm classes | `SimpleStrategies/Ichimoku_LO_*.py` | no (regenerate) |

**Data caveat.** 1 h data for AAVE, BCH, DOT, NEAR and ZEC starts 2024-04-28. Ichimoku's 1 h trend
filter therefore blocks those pairs before then, in the baseline too (`results/census.json`).
