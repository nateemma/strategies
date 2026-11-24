"""058 registries: architectures (+ capacity sizes), labels, input sets — by name (contracts/architecture.md).

The harness core never names a pair or a strategy: labels and input sets name a *provider* (a strategy class whose own
steps build the frame / labels, or a plain function), registered here; outside users register their own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


class Unknown(KeyError):
    """an unregistered name (CLI exit 2)"""


# ------------------------------------------------------------------ architectures
@dataclass
class ArchEntry:
    name: str
    cls: Any                                   # an MLXClassifierNary subclass (implements create_model)
    sizes: dict[str, dict] = field(default_factory=lambda: {"m": {}})
    excluded: str | None = None                # reason, if memory-unsafe etc.


ARCHS: dict[str, ArchEntry] = {}

# sizes as class-attribute overrides on a dynamic subclass; "m" = the class's own defaults (production)
_LSTM_SIZES = {"m": {}, "l": {"v_width": 2}, "xl": {"v_width": 4}}
# 058 m1 amendment 2026-11-22: "v2" = a corrected Transformer (rotary positions, last-bar pooling, final LayerNorm,
# FFN 4x, dropout 0.1); "m" = the class defaults
_SIZES = {"TRANSFORMER_FAM": {"m": {}, "v2": {"hp": {"d_model": 64, "heads": 4, "layers": 2, "ffn_mult": 4, "pos": "rope",
                                                   "dropout": 0.1, "pool": "last", "final_norm": True}}}}
_EXCLUDED = {"ROCKET": "018: 48-72 GB at seq 16", "Mamba": "018: memory", "Mamba2": "018: memory",
             "TSMamba": "018: memory"}


def register_arch(name: str, cls, sizes: dict[str, dict] | None = None, excluded: str | None = None) -> None:
    ARCHS[name] = ArchEntry(name, cls, sizes or {"m": {}}, excluded)


_BUILTINS_LOADED = False


def _builtin_archs() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:            # not `if ARCHS`: a plug-in registered first must not hide the built-ins
        return
    from NNNClassifierMLX import ClassifierTypeMLX, _LSTMVariantBase

    for m in ClassifierTypeMLX:
        cls = m.value
        sizes = _LSTM_SIZES if isinstance(cls, type) and issubclass(cls, _LSTMVariantBase) else None
        sizes = _SIZES.get(m.name, sizes)
        ARCHS.setdefault(m.name, ArchEntry(m.name, cls, sizes or {"m": {}}, _EXCLUDED.get(m.name)))
    from research.flh import carve        # 058 m1c: CARVE_FAM, L0_FAM (self-sizing Transformers)

    carve.register()
    _BUILTINS_LOADED = True


def arch(name: str) -> ArchEntry:
    _builtin_archs()
    if name not in ARCHS:
        raise Unknown(f"architecture {name!r} not registered")
    return ARCHS[name]


def sized_class(name: str, size: str):
    """the architecture class with the size's attribute overrides (a dynamic subclass; no new file)"""
    e = arch(name)
    if e.excluded:
        raise Unknown(f"architecture {name!r} excluded: {e.excluded}")
    if size not in e.sizes:
        raise Unknown(f"architecture {name!r} has no size {size!r} (sizes {sorted(e.sizes)})")
    ov = e.sizes[size]
    return type(f"{e.cls.__name__}__{size}", (e.cls,), dict(ov)) if ov else e.cls


# ------------------------------------------------------------------ labels
@dataclass
class LabelEntry:
    name: str
    kind: str                                  # "class3": SELL 0 / HOLD 1 / BUY 2, UNKNOWN -1
    horizon: int                               # declared forward reach (bars); the self-test must confirm it
    strategy: str | None = None                # provider: strategy class whose get_training_labels is the label
    fn: Callable | None = None                 # or: fn(frame: DataFrame, **params) -> int array
    params: dict = field(default_factory=dict)
    row_filter: tuple = ()                     # e.g. (("volume", "gt", 0.0),): last bar must pass (train and val)
    uses_past: bool = True                     # strategy labels read indicators (bars <= t) as well
    drop_columns: tuple = ()                   # frame columns removed before the provider's labels (e.g. a mask)


LABELS: dict[str, LabelEntry] = {}


def register_label(name: str, kind: str = "class3", horizon: int = 48, **kw) -> None:
    LABELS[name] = LabelEntry(name, kind, horizon, **kw)


def _builtin_labels() -> None:
    if LABELS:
        return
    from research.flh.labels import ret_sign

    # 034 / B+ price-path labels (034's recipe classes; the label is the class's own get_training_labels)
    for tag, cls in {"multi_horizon_vote": "NNNC_LB_MHV", "risk_adj_future": "NNNC_LB_RAF",
                     "optimal_signals": "NNNC_LB_OPT", "future_sharpe": "NNNC_LB_FSH",
                     "local_extrema": "NNNC_LB_LEX", "forward_mae": "NNNC_LS_FMAE",
                     "quantile_future": "NNNC_LS_QF"}.items():
        register_label(tag, strategy=cls)
    # future Sharpe without its present-state mask: labels_future_sharpe(_sell) zero every signal where the bar's own
    # adx_scaled <= -0.2 (df.get falls back to zeros > -0.2 when the column is absent); 058 found adx_scaled alone
    # scores AUC .77 against the masked label. uses_past=False: the self-test must see no dependence on bars < t.
    register_label("future_sharpe_nomask", strategy="NNNC_LB_FSH", drop_columns=("adx_scaled",), uses_past=False)
    # ATR triple barrier exactly as cs_tba (volume > 0 rows only)
    register_label("triple_barrier_atr", strategy="NNNC_CS_TBA", row_filter=(("volume", "gt", 0.0),))
    # the indicator label (reference: every architecture reproduces it)
    register_label("gbb_path", strategy="NNNC_A_Raw_Open")
    # sign of the 48-bar return an entry at the next open earns (= the card's fwd_ret sign; mt2drs)
    register_label("ret_sign_h48", horizon=48, fn=ret_sign, params={"h": 48}, uses_past=False)


def label(name: str) -> LabelEntry:
    _builtin_labels()
    if name not in LABELS:
        raise Unknown(f"label {name!r} not registered")
    return LABELS[name]


# ------------------------------------------------------------------ input sets
@dataclass
class InputEntry:
    name: str
    strategy: str                              # provider: its own frame steps and model input columns
    extra: Callable | None = None              # extra(frame, pair, pairs, datadir) -> {col: Series} appended (causal)


INPUTS: dict[str, InputEntry] = {}


def register_inputs(name: str, strategy: str, extra: Callable | None = None) -> None:
    INPUTS[name] = InputEntry(name, strategy, extra)


def _builtin_inputs() -> None:
    if INPUTS:
        return
    from research.flh.inputs import xasset_extra

    register_inputs("aro24", "NNNC_A_Raw_Open")           # ARO's 24 indicators
    register_inputs("raw8", "NNNC_ForwardMAE_Raw")        # the 8 raw price features
    register_inputs("raw8_xa", "NNNC_ForwardMAE_Raw", extra=xasset_extra)   # + mt2dxa's 26 cross-asset columns
    register_inputs("har", "NNNC_HAR")                    # 059 addendum 1: multi-scale returns / realised / Parkinson vol
    register_inputs("har_xa", "NNNC_HAR", extra=xasset_extra)   # 059 addendum 2: har + mt2dxa's 26 cross-asset columns


def inputs(name: str) -> InputEntry:
    _builtin_inputs()
    if name not in INPUTS:
        raise Unknown(f"input set {name!r} not registered")
    return INPUTS[name]
