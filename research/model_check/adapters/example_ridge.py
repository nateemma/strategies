"""057 worked-example adapter (docs/MODEL_CHECK.md, "Add your own model"). Copy this file for your own model family.

It reads the artefacts research/model_check/examples/ridge_world.make() writes (set MODEL_CHECK_EXAMPLE_DIR, default
research/model_check/examples/_world). Every method maps one thing the check needs to where YOUR model keeps it.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from research.model_check.core.spec import ModelSpec, register
from research.model_check.examples import ridge_world as W


def _root() -> Path:
    return Path(os.environ.get("MODEL_CHECK_EXAMPLE_DIR", Path(__file__).resolve().parents[1] / "examples" / "_world"))


@register("example_ridge")
class ExampleRidgeAdapter:
    name = "example_ridge"
    version = "1"

    def spec(self, plan: dict) -> ModelSpec:
        # what the model is: a regressor of the 16-bar forward return, one output, four inputs
        return ModelSpec(family=self.name, model_class=plan["base_strategy"], plan=plan["run_id"], task="regression",
                         horizon=W.H, heads=("pred",), input_columns=W.FEATURES)

    def ensure_fold_classes(self, plan: dict) -> None:
        return None                                   # nothing to generate: models are files

    def pairs(self, plan: dict) -> list[str]:
        return list(W.PAIRS)

    def model_key(self, plan: dict, fold: dict) -> str:
        # anything that changes when the fold's model changes (here: a hash of its saved parameters)
        return hashlib.sha256((_root() / "models" / f"{fold['fold_id']}.json").read_bytes()).hexdigest()[:16]

    def fold_predictions(self, plan: dict, fold: dict) -> pd.DataFrame:
        # the fold's stored out-of-sample predictions on its test window (from your own walk-forward run)
        d = pd.read_parquet(_root() / "predictions" / f"{fold['fold_id']}.parquet")
        return pd.DataFrame({"date": pd.to_datetime(d["date"], utc=True), "pair": d["pair"], "pred__pred": d["pred"]})

    def fold_replay(self, plan: dict, fold: dict, n_bars: int) -> pd.DataFrame:
        # re-predict the first days of the test window LIVE from the saved model (same inputs, same history)
        model = json.loads((_root() / "models" / f"{fold['fold_id']}.json").read_text())
        start = pd.Timestamp(fold["test_start"], tz="UTC")
        end = start + pd.Timedelta(days=max(2, n_bars // 96 + 1))
        rows = []
        for p in W.PAIRS:
            df = self.frame(p)
            m = ((df["date"] >= start) & (df["date"] < end)).to_numpy()
            rows.append(pd.DataFrame({"date": df["date"][m], "pair": p,
                                      "pred__pred": W.predict(model, df.loc[m, list(W.FEATURES)].to_numpy(float))}))
        return pd.concat(rows, ignore_index=True)

    def frame(self, pair: str) -> pd.DataFrame:
        # full history: OHLCV + the model's inputs exactly as the model sees them
        df = pd.read_parquet(_root() / "data" / f"{pair.replace('/', '_')}.parquet")
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return pd.concat([df[["date", "open", "high", "low", "close", "volume"]], W.features(df)], axis=1)

    def label(self, df: pd.DataFrame, head: str) -> np.ndarray:
        return W.target(df)                           # the model's OWN training target function

    def trained_label_agreement(self, plan: dict, folds) -> float:
        # the label the check computes vs the targets the models were actually trained on
        t = pd.read_parquet(_root() / "training_targets.parquet")
        same = total = 0
        for p in W.PAIRS:
            a = W.target(self.frame(p))
            b = t[t["pair"] == p]["y"].to_numpy(float)
            ok = np.isclose(a, b, atol=1e-12) | (np.isnan(a) & np.isnan(b))
            same, total = same + int(ok.sum()), total + len(a)
        return round(same / total, 6)

    def scaler_provenance(self, plan: dict, fold: dict) -> list[dict]:
        # every fitted artefact: here the per-fold standardiser, fitted on that fold's training span only (permitted)
        m = json.loads((_root() / "models" / f"{fold['fold_id']}.json").read_text())
        return [{"kind": "other", "file": f"models/{fold['fold_id']}.json:standardiser", "shared": False,
                 "fit_span": {"fit_start": m["fit_start"], "fit_end": m["fit_end"]}}]

    def training_records(self, plan: dict, fold: dict) -> dict | None:
        return None                                   # a closed-form ridge has no epochs

    def warmup(self, plan: dict, fold: dict) -> dict:
        return {"inference_startup": 0, "normaliser_window": None}   # no causal normaliser
