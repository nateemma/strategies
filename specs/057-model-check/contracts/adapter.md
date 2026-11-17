# Contract: model-family adapter

An adapter is one Python module under `research/model_check/adapters/` registered by name. The core imports only
this interface; nothing family-specific lives in the core (FR-021).

```python
class Adapter(Protocol):
    name: str                                    # "nnpredict", "nnnc", "nnmt", or a user's
    version: str                                 # bumped when the adapter's behaviour changes

    def spec(self, plan: dict) -> ModelSpec: ...                       # task, horizon, heads, input columns, seeds
    def fold_predictions(self, plan: dict, fold: dict) -> pd.DataFrame: ...
        # one inference pass over the fold's test window through the fold's trained weights, strict (never trains);
        # columns: date, pair, pred__<head>, candidate (optional)
    def fold_replay(self, plan: dict, fold: dict, timerange: str) -> pd.DataFrame: ...
        # the same as fold_predictions over a short sub-range (the replay check)
    def frame(self, pair: str) -> pd.DataFrame: ...
        # full-history per-pair frame: date, open, high, low, close, volume, and the model's input columns
    def label(self, df: pd.DataFrame, head: str) -> np.ndarray: ...   # via the model class's own label method
    def scaler_provenance(self, plan: dict, fold: dict) -> list[dict]: ...
        # every fitted scaler applied to this fold's inputs: {"file", "hash", "columns", "fit_end" | None (unrecorded),
        # "shared": bool, "center", "scale"}; [] = no fitted scaler (e.g. only causal normalisation)
    def training_records(self, plan: dict, fold: dict) -> dict | None: ...  # per-epoch losses / stop epoch, or None
```

Rules:
- `fold_predictions` must not apply strategy gates to the prediction itself (it may report `candidate` separately).
- `label` must be the class's own method bound on an uninitialised instance (the 039/model_calibration pattern), not
  a re-implementation.
- `frame` input columns must be the exact columns, transforms and order the model sees (for `raw_ind`:
  `model_inputs()` after `scale_dataframe`).
- An adapter that cannot provide a field returns `None`; the core reports it as unavailable.
