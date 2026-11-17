"""057 model check: the model description an adapter supplies, the adapter interface and the registry
(specs/057-model-check/data-model.md ModelSpec, contracts/adapter.md). Nothing family-specific lives here."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd


class Refused(Exception):
    """A precondition failed; the CLI exits 2 with this message (contracts/cli.md)."""


@dataclass(frozen=True)
class ModelSpec:
    family: str
    model_class: str
    plan: str
    task: str                                   # "regression" | "classification"
    horizon: int                                # label look-ahead in bars
    heads: tuple[str, ...]
    input_columns: tuple[str, ...]
    traded_class: str | None = None             # classification: the class the strategy trades
    seeds: tuple[str, ...] = ()                 # other plans = the same model under another seed
    timeframe_minutes: int = 15
    extra: dict = field(default_factory=dict)   # adapter notes recorded in the report

    def __post_init__(self):
        if self.task not in ("regression", "classification"):
            raise ValueError(f"task {self.task!r}")
        if self.task == "classification" and not self.traded_class:
            raise ValueError("classification needs traded_class")
        if self.horizon < 1 or not self.heads:
            raise ValueError("horizon >= 1 and at least one head required")

    @property
    def model_id(self) -> str:
        return f"{self.family}__{self.model_class}__{self.plan}"


class Adapter(Protocol):
    name: str
    version: str

    def spec(self, plan: dict) -> ModelSpec: ...
    def fold_predictions(self, plan: dict, fold: dict) -> pd.DataFrame: ...
    def fold_replay(self, plan: dict, fold: dict, n_bars: int) -> pd.DataFrame: ...
    def frame(self, pair: str) -> pd.DataFrame: ...
    def label(self, df: pd.DataFrame, head: str) -> np.ndarray: ...
    def scaler_provenance(self, plan: dict, fold: dict) -> list[dict]: ...
    def training_records(self, plan: dict, fold: dict) -> dict | None: ...
    def warmup(self, plan: dict, fold: dict) -> dict: ...
    def ensure_fold_classes(self, plan: dict) -> None: ...


_REGISTRY: dict[str, Callable[[], Adapter]] = {}


def register(name: str):
    def deco(factory):
        if name in _REGISTRY:
            raise ValueError(f"adapter {name!r} registered twice")
        _REGISTRY[name] = factory
        return factory
    return deco


def get_adapter(name: str) -> Adapter:
    import research.model_check.adapters

    if name not in _REGISTRY:
        raise Refused(f"unknown adapter {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def registered() -> list[str]:
    return sorted(_REGISTRY)
