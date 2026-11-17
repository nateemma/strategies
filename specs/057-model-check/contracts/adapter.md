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
    def fold_replay(self, plan: dict, fold: dict, n_bars: int) -> pd.DataFrame: ...
        # re-predicts the FIRST n_bars of the fold's test window with the same load start and warm-up as
        # fold_predictions (causal normalisers then see identical history); the replay check
    def warmup(self, plan: dict, fold: dict) -> dict: ...
        # {"inference_startup": int, "normaliser_window": int | None} for warm-up parity (FR-016b)
    def ensure_fold_classes(self, plan: dict) -> None: ...
        # generate missing per-fold classes exactly as evaluation/run_folds.py does (they are untracked)
    def frame(self, pair: str) -> pd.DataFrame: ...
        # full-history per-pair frame: date, open, high, low, close, volume, and the model's input columns
    def label(self, df: pd.DataFrame, head: str) -> np.ndarray: ...   # via the model class's own label method
    def scaler_provenance(self, plan: dict, fold: dict) -> list[dict]: ...
        # every fitted artefact applied to this fold's inputs or labels: {"kind": "fixed_input_scaler" | "other",
        # "file", "hash", "columns", "fit_span" (from <name>.fitspan.json), "shared": bool, "center", "scale"};
        # [] = none (e.g. only causal normalisation)
    def training_records(self, plan: dict, fold: dict) -> dict | None: ...  # per-epoch losses / stop epoch, or None
```

Rules:
- `fold_predictions` must not apply strategy gates to the prediction itself (it may report `candidate` separately).
- `label` must be the class's own method bound on an uninitialised instance (the 039/model_calibration pattern), not
  a re-implementation.
- `frame` input columns must be the exact columns, transforms and order the model sees (for `raw_ind`:
  `model_inputs()` after `scale_dataframe`).
- An adapter that cannot provide a field returns `None`; the core reports it as unavailable.
