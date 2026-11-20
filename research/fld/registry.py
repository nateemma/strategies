"""059 registries: input sets and label kinds. Strategy-agnostic: entries are registered, never hard-coded in the
core modules (FR-004). Built-in entries are registered by `research.fld.builtin`."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class InputSet:
    name: str
    builder: Callable                  # builder(pair) -> DataFrame(date, <columns>) causal; or None with provider
    provider: str | None = None        # flh input-set name: read from research/flh's cached frames
    summary: dict = field(default_factory=lambda: {"windows": (16, 64, 256)})
    wide: int = 40                     # above this many base columns: per-fold de-dup + PCA (research R4)
    pca_k: int = 8
    note: str = ""


@dataclass
class LabelKind:
    name: str
    fn: Callable                       # fn(F: future + state table, h, **params) -> int8 array (0/1/2, -1 unknown)
    type: str                          # "direction" | "volatility"


INPUT_SETS: dict[str, InputSet] = {}
LABEL_KINDS: dict[str, LabelKind] = {}


def register_input_set(name: str, builder: Callable | None = None, provider: str | None = None, **kw) -> InputSet:
    if (builder is None) == (provider is None):
        raise ValueError("an input set needs exactly one of builder / provider")
    INPUT_SETS[name] = InputSet(name, builder, provider, **kw)
    return INPUT_SETS[name]


def register_label_kind(name: str, fn: Callable, type: str) -> LabelKind:
    if type not in ("direction", "volatility"):
        raise ValueError(type)
    LABEL_KINDS[name] = LabelKind(name, fn, type)
    return LABEL_KINDS[name]


def input_set(name: str) -> InputSet:
    from research.fld import builtin  # noqa: F401  (registers the built-ins once)

    if name not in INPUT_SETS:
        raise KeyError(f"input set {name!r} is not registered")
    return INPUT_SETS[name]


def label_kind(name: str) -> LabelKind:
    from research.fld import builtin  # noqa: F401

    return LABEL_KINDS[name]
