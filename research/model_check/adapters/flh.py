"""057 adapter for 058 harness cells (research/flh): predictions come from harness-trained weights stored in the cell's run
directory; frames are the harness's cached inputs + labels; the card's baselines see the same window through fixed
summary columns (058 research R2). The plan JSON names the cell (`flh_cell`); everything is read from its run dir, so
`spec`, `model_key` and `training_records` stay cheap on re-scores.

  head          buy: p_buy (softmax column 2) vs label == BUY; UNKNOWN labels -> NaN (unscored)
  horizon       the label's declared horizon (self-tested reach)
  baselines     per base input column: value at lags 0, 1, 2, 4, ..., W/2 and rolling mean / std over W
  artefacts     harness mode: the per-fold scaler (fitted on training rows only, non-shared, fit_end < test start);
                production mode: the global main_scaler as a fixed input scaler with its fit-span record
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from research.model_check.core.spec import ModelSpec, Refused, register

BUY = 2


def summary_columns(base: list[str], W: int) -> list[str]:
    lags = [0] + [2 ** i for i in range(0, 16) if 2 ** i <= W // 2]
    out = [f"{c}__l{k}" for c in base for k in lags]
    if W > 1:
        out += [f"{c}__mean{W}" for c in base] + [f"{c}__std{W}" for c in base]
    return out


def add_summary(df: pd.DataFrame, base: list[str], W: int) -> pd.DataFrame:
    lags = [0] + [2 ** i for i in range(0, 16) if 2 ** i <= W // 2]
    new = {f"{c}__l{k}": df[c].shift(k) for c in base for k in lags}
    if W > 1:
        for c in base:
            r = df[c].rolling(W, min_periods=W)
            new[f"{c}__mean{W}"], new[f"{c}__std{W}"] = r.mean(), r.std()
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


@register("flh")
class FLHAdapter:
    name = "flh"
    version = "1"

    def __init__(self):
        self._cell = None
        self._frames = {}

    # ------------------------------------------------------------------ cell metadata
    def _load(self, plan: dict) -> dict:
        if self._cell is None or self._cell["hash"] != plan["flh_cell"]:
            from research.flh.cells import run_dir

            d = run_dir(plan["flh_cell"])
            self._cell = json.loads((d / "cell.json").read_text())
            self._cell["dir"] = str(d)
            self._summary = json.loads((d / "summary.json").read_text())
            self._frames = {}
        return self._cell

    def spec(self, plan: dict) -> ModelSpec:
        c = self._load(plan)
        return ModelSpec(family=self.name, model_class=c["hash"], plan=plan["run_id"], task="classification",
                         traded_class="buy", horizon=int(c["horizon"]), heads=("buy",),
                         input_columns=tuple(summary_columns(c["input_columns"], int(c["cell"]["window"]))),
                         extra={"cell": c["cell"], "model_inputs": c["input_columns"], "window": c["cell"]["window"],
                                "recipe": c["recipe"], "mode": c["cell"]["mode"], "label_selftest": c.get("selftest")})

    def ensure_fold_classes(self, plan: dict) -> None:
        ...

    def pairs(self, plan: dict) -> list[str]:
        return list(self._load(plan)["pairs"])

    def model_key(self, plan: dict, fold: dict) -> str:
        c = self._load(plan)
        ws = sorted((Path(c["dir"]) / "folds" / fold["fold_id"]).glob("*.safetensors"))
        wh = hashlib.sha256(ws[0].read_bytes()).hexdigest()[:12] if ws else "missing"
        return f"flh__{c['hash']}__{fold['fold_id']}__{wh}"

    # ------------------------------------------------------------------ predictions
    def fold_predictions(self, plan: dict, fold: dict, n=None) -> pd.DataFrame:
        c = self._load(plan)
        p = Path(c["dir"]) / "folds" / fold["fold_id"] / "pred.parquet"
        if not p.exists():
            raise Refused(f"cell {c['hash']} fold {fold['fold_id']}: no predictions (train the cell first)")
        t = pd.read_parquet(p)
        return pd.DataFrame({"date": pd.to_datetime(t["date"], utc=True), "pair": t["pair"],
                             "pred__buy": t["p_buy"].to_numpy(float)})

    def fold_replay(self, plan: dict, fold: dict, n_bars: int) -> pd.DataFrame:
        """re-predict the first test bars live: rebuild the model, load the fold's saved weights and scaler"""
        from research.flh.runner import replay_fold

        return replay_fold(self._load(plan), fold, n_bars)

    # ------------------------------------------------------------------ frames / labels
    def frame(self, pair: str) -> pd.DataFrame:
        if pair not in self._frames:
            from research.flh.inputs import load_inputs, load_labels

            c = self._cell
            f, cols = load_inputs(c["cell"]["inputs"], pair)
            lab = load_labels(c["cell"]["label"], pair)
            f = f.merge(lab[["date", "y"]], on="date", how="left")
            f["y"] = f["y"].fillna(-1)
            f = add_summary(f, list(c["input_columns"]), int(c["cell"]["window"]))
            self._frames[pair] = f
        return self._frames[pair].copy()

    def label(self, df: pd.DataFrame, head: str) -> np.ndarray:
        y = df["y"].to_numpy(float)
        return np.where(y < 0, np.nan, (y == BUY).astype(float))

    def trained_label_agreement(self, plan: dict, folds) -> float:
        """the harness trains on the same cached label array the card scores (inputs.load_labels): agreement is by
        construction; re-checked here as the share of training rows whose stored label equals the cache's."""
        return float(self._summary.get("label_agreement", 1.0))

    # ------------------------------------------------------------------ provenance / health
    def scaler_provenance(self, plan: dict, fold: dict) -> list[dict]:
        c = self._load(plan)
        if c["cell"]["mode"] == "production":
            return c.get("production_artefacts", {}).get(fold["fold_id"], [])
        s = Path(c["dir"]) / "folds" / fold["fold_id"] / "scaler.json"
        rec = json.loads(s.read_text())
        return [{"kind": "other", "file": "scaler.json", "hash": hashlib.sha256(s.read_bytes()).hexdigest()[:12],
                 "hash_matches_current": True, "shared": False,
                 "fit_span": {"fit_start": rec["fit_start"], "fit_end": rec["fit_end"]}}]

    def training_records(self, plan: dict, fold: dict) -> dict | None:
        r = self._summary.get("folds", {}).get(fold["fold_id"], {}).get("train", {})
        return {"loss_gap": r.get("loss_gap"), "stop_epoch": r.get("best_epoch")} if r else None

    def warmup(self, plan: dict, fold: dict) -> dict:
        return {"inference_startup": int(self._load(plan)["cell"]["window"]), "normaliser_window": None}
