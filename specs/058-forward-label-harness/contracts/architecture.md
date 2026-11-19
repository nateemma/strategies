# Plug-in contract: architectures, labels, input sets

## Architecture
A class deriving from `Predictors.MLXClassifierNary.MLXClassifierNary` (as every `ClassifierTypeMLX` member does) that
implements:

```python
def create_model(self, seq_len: int, num_features: int) -> mlx.nn.Module:
    """Module mapping (B, seq_len, num_features) float32 -> (B, 3) softmax probabilities.
    Optional attribute `extra_loss` (mx.array) on the module is added to the loss."""
```

Register: `registry.register_arch(name, cls, sizes={"s": {...}, "m": {}, "l": {...}}, memory_class="small|medium|large")`
where each size is a dict of class-attribute overrides applied on a dynamic subclass. Built-in architectures are
registered from `ClassifierTypeMLX`. No harness core edit is needed.

## Label
`registry.register_label(name, fn, kind="class3"|"regression", horizon=H, params={...})` where
`fn(df: DataFrame, **params) -> np.ndarray` (len(df); class3 values in {0,1,2} or -1 for UNKNOWN; regression float,
NaN for unknown). `df` has `date, open, high, low, close, volume` and the input-set columns. The label must pass the
look-ahead self-test (reach ≤ H forward, none backward unless declared `uses_past=True`).

## Input set
`registry.register_inputs(name, builder, columns)` where `builder(pair_frame) -> DataFrame` adds the columns from
raw OHLCV (unscaled). Must be causal (column at t uses bars ≤ t only); the cache build checks causality by the same
perturbation test as labels.
