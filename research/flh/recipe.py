"""058 training recipes. `production` = the NNNC loop's settings (Predictors/MLXClassifierNary.py, MLXBasePredictor.py):
focal loss with alpha from balanced class weights and gamma from their max/min ratio, Adam 1e-4, global-norm clip 1.0,
batch 2048, ReduceLROnPlateau (patience 8, x0.1, floor 1e-6), early stop on val MCC (patience 20), <= 100 epochs,
validation = the last 20% of the training span. Variants override fields by name (recipes/*.json)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Recipe:
    name: str = "production"
    objective: str = "focal"               # focal | ce_weighted | ce
    class_weighting: str = "balanced"      # balanced | none
    lr: float = 1e-4
    plateau_patience: int = 8
    plateau_factor: float = 0.1
    lr_floor: float = 1e-6
    early_stop_metric: str = "val_mcc"     # val_mcc | val_loss | val_auc_buy
    patience: int = 20
    max_epochs: int = 100
    batch_size: int = 2048
    grad_clip: float = 1.0
    val_fraction: float = 0.2
    train_stride: int = 1                  # every k-th training row (1 = production)

    def as_dict(self) -> dict:
        return asdict(self)


PRODUCTION = Recipe()
RECIPES: dict[str, Recipe] = {"production": PRODUCTION}


def load_variants(path: str | Path) -> list[Recipe]:
    """[{"name": ..., "space": ..., <field overrides>}, ...] applied over production, in file order"""
    out = []
    for v in json.loads(Path(path).read_text())["variants"]:
        ov = {k: v[k] for k in v if k not in ("space", "why")}
        out.append(replace(PRODUCTION, **ov))
    return out


def get(name: str) -> Recipe:
    if name in RECIPES:
        return RECIPES[name]
    p = HERE / "recipes" / f"{name}.json"
    if p.exists():
        d = json.loads(p.read_text())
        return replace(PRODUCTION, **{k: d[k] for k in d if k not in ("space", "why", "adopted_from")})
    raise KeyError(f"recipe {name!r} not found")


def class_weights(y, n_classes: int = 3) -> list[float]:
    """balanced N / (K * count) over the PRESENT classes; an absent class weighs 0 (2-class labels: no HOLD)"""
    import numpy as np

    y = np.asarray(y)
    counts = np.array([(y == c).sum() for c in range(n_classes)], float)
    k = int((counts > 0).sum())
    return [float(len(y) / (k * c)) if c > 0 else 0.0 for c in counts]


def focal_params(weights: list[float], objective: str) -> tuple[list[float], float]:
    """(alpha, gamma) as production derives them (calculate_alpha / calculate_gamma), over present classes"""
    import numpy as np

    w = np.asarray(weights, float)
    present = w > 0
    if objective == "ce":
        a = np.where(present, 1.0 / present.sum(), 0.0)
        return a.tolist(), 0.0
    a = w / w.sum()
    if objective == "ce_weighted":
        return a.tolist(), 0.0
    ap = a[present]
    ratio = ap.max() / ap.min()
    g = 0.0 if ratio < 1.2 else 0.5 if ratio < 2.0 else 1.0 if ratio < 5.0 else 1.5
    return a.tolist(), g
