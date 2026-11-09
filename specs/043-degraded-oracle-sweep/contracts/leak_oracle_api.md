# Contract: `utils/LeakOracle.py`

The reusable instrument. It has no strategy-specific code, and every name below is public.

```python
class LeakOracleRefused(RuntimeError): ...

def register_leaked_signal(name: str, value_fn, horizon: int | str) -> None
    # value_fn(strategy, dataframe) -> pd.Series aligned to dataframe.index
    # idempotent for the same (name, value_fn); a different value_fn for an existing name raises

def leaked_signal(name: str) -> LeakedSignal          # KeyError -> LeakOracleRefused

def bar_uniform(seed: int, pair: str, dates: pd.Series, stream: int = 0) -> np.ndarray   # U(0,1)
def bar_normal(seed: int, pair: str, dates: pd.Series) -> np.ndarray                   # N(0,1)
    # pure functions of (seed, pair, timestamp[, stream]); independent of frame length/order

def oracle_bits(r, sigma, config: dict, u, z) -> np.ndarray   # int8; NaN r -> 0 (ineligible)
def trailing_sigma(close: pd.Series, horizon: int, window=48) -> pd.Series   # std(1-candle log ret, 48) * sqrt(horizon)

ALLOWED_RUNMODES = frozenset({"backtest", "hyperopt"})

class LeakOracleMixin:
    LEAK_SIGNAL: str | None = None
    LEAK_ORACLE: dict = {"mode": "off"}
    LEAK_SINK_DIR: Path   # default <repo>/user_data/data/leak_oracle

    def __init__(self, config, ...)           # THE startup refusal: config["runmode"] outside ALLOWED_RUNMODES
                                              # raises unless off (freqtrade swallows bot_start exceptions)
    def bot_start(self, **kw)                 # repeats the check (dp.runmode)
    def populate_entry_trend(self, df, md)    # super(); off -> returned unchanged (same object)
                                              # else: enter_long cleared on candidates with bit' == 0;
                                              #       sink written
```

**Guarantees**
1. Off: `populate_entry_trend` returns exactly what `super()` returned. No column is added, the sink
   is not written, and nothing is hashed.
2. In a non-off mode, outside `ALLOWED_RUNMODES`, construction raises, so freqtrade exits before
   any trade. `bot_start` and `populate_entry_trend` repeat the check.
3. Bars with NaN `r` (the last N) are never entered in non-off modes.
4. The same (config, pair, bar) always gives the same bit'.
5. Replay mode: a candidate absent from the replay file is never entered.

# Contract: research CLIs (`research/leak_oracle/`)

Run from `user_data/strategies` with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m`.

| Module | Args | Writes | Exit |
|---|---|---|---|
| `bytecheck` | `<export A> <export B>` | — | 0 identical / 1 differ |
| `census` | — | prints candidates, class balance and tie share per era | 0 |
| `generate` | `--grid preregistration.json` | `SimpleStrategies/Ichimoku_LO_<tag>.py` + plans in `research/leak_oracle/plans/` | 0 / 2 refused (no calibration for mag arms) |
| `calibrate` | `--census Ichimoku_LO_perfect` | `calibration.json` | 0 |
| `sweep` | `--arms <tag,...>|all [--dry-run]` | runs `run_folds.py` per plan, sequential | 0 / 1 on any failed window |
| `cells` | — | `results/cells.json` | 0 / 5 missing records |
| `predictors` | `--seed 1` | `results/achievable.json` | 0 / 3 null control failed |
| `verdict` | — | `results/verdict.json`, prints verdict | 0 / 2 refused (rule not committed first) |
| `report` | — | `research/leak_oracle/report.md` | 0 |
