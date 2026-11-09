# Contract: `utils/LeakOracle.py` — additions for 044

Extends `specs/043-degraded-oracle-sweep/contracts/leak_oracle_api.md`. Every 043 call keeps its
behavior, with one removal: the mixin no longer overrides `bot_start`. BaseStrategy lists `bot_start` in
`MODEL_KEY_METHODS`, so an override re-keys every NN model (found in T007), and the refusal there never
stopped freqtrade anyway (it swallows bot_start exceptions; 043 finding). Construction and
`populate_entry_trend` still refuse. The one 043 test assertion on `bot_start` is dropped.

```python
def register_leaked_signal(name: str, value_fn, horizon: int | str, sigma_fn=None) -> None
    # NEW optional sigma_fn(strategy, dataframe) -> array aligned to dataframe.index: the magnitude-noise
    # scale. None (default) = trailing_sigma(close, horizon), exactly as in 043.
    # Re-registration is idempotent only when sigma_fn is the same too.

MODES = ("off", "perfect", "flip", "magnitude", "replay", "census")
    # NEW "census": computes r, sigma, u, z and writes the sink like every other mode, but blocks NOTHING
    # (oracle_bit recorded = bit). Its trades must equal off's. Refused outside backtest like every
    # non-off mode.

class LeakOracleMixin:
    MODEL_KEY_IGNORED = ("LEAK_SIGNAL", "LEAK_ORACLE", "LEAK_SINK_DIR")   # NEW: never re-keys a model
```

## Width-oracle strategy (`NNNC/NNNC_W_FREE_WX.py`, committed)

```python
register_leaked_signal("bb_width_expansion_24", value_fn, 24, sigma_fn=lambda s, df: np.ones(len(df)))
    # value_fn: log(bb_width.shift(-24) / bb_width) - log(strategy.WIDTH_EXPANSION_K); NaN where unknown

class NNNC_W_FREE_WX(LeakOracleMixin, NNNC_W_FREE):
    LEAK_SIGNAL = "bb_width_expansion_24"
    WIDTH_EXPANSION_K = 1.0
    MODEL_KEY_IGNORED = ("WIDTH_EXPANSION_K",)

class NNNC_W_FREE_Y22(NNNC_W_FREE):          # NNNC/NNNC_W_FREE_Y22.py, committed
    WIDTH_CUTS = {**NNNC_W_FREE.WIDTH_CUTS, "20230102-20260907": NNNC_W_FREE.WIDTH_CUTS["20210101-20260614"]}

class NNNC_W_FREE_Y22_WX(LeakOracleMixin, NNNC_W_FREE_Y22): ...   # same three attributes
```

Generated arm classes (gitignored): `NNNC_W_FREE_WX_{tag}` / `NNNC_W_FREE_Y22_WX_{tag}` setting only
`LEAK_ORACLE` and `WIDTH_EXPANSION_K`.

## Study CLI (`research/width_oracle/`, run from `user_data/strategies` with `PYTHONPATH=.:evaluation`)

| Command | Reads | Writes | Refuses when |
|---|---|---|---|
| `generate --stage census\|gate\|ladder` | preregistration.json, k.json (not for census) | arm classes, `plans/` | k missing for a non-census arm; a model key ≠ NNNC_W_FREE's |
| `sweep --arms census,off,perfect\|ladder\|replay` | plans | `sweep_log.jsonl`, run_folds results | a plan missing; marks failed unless `DONE n/n` |
| `census` | census arm sinks | `results/census.json`, `results/k.json` | any window missing; census trades ≠ off trades |
| `cells` | run_folds results, sinks | `results/cells.json` | (records missing windows; exit 5) |
| `gate` | cells | `results/gate.json` | rule committed after cells; missing windows; model key mismatch |
| `calibrate`, `predictors` | census | `results/calibration.json`, `results/achievable.json` | gate not passed |
| `verdict` | gate, cells, achievable | `results/verdict.json` | as 043 + gate/ladder/key checks |
| `report` | all results | `report.md` | verdict missing |
