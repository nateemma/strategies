"""057 adapter: NNPredict regressors (e.g. NNP_TGT_RAW16). Everything NNPredict-specific lives here.

  predictions   research/nnnc_framework/signals.fold_table (family NNPredict): the strategy's own indicators +
                inference over the fold's test window through the fold's trained weights, strict model key
  head          predict_gain (the regressor's output); task regression; horizon TARGET_H (else HORIZON)
  inputs        model_inputs() after scale_dataframe(), on a frame built by the strategy's own steps
                (DataframePopulator MINIMAL + add_additional_indicators), exactly what the model sees
  label         the strategy's own get_training_labels on that frame
  artefacts     the fold manifest's main scaler (a shared fixed input scaler, XI 1.2.0) with its fit-span record
                and a refit on the fold's training span; any other manifest-recorded fitted file is 'other'
  warm-up       startup_candle_count vs the causal input normaliser window (NNPredict/_inputs.NORM_WINDOW)
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from research.model_check.core.folds import STRAT
from research.model_check.core.spec import ModelSpec, Refused, register

ROOT = STRAT.parents[1]
CONFIG_DEFAULT = "user_data/strategies/config/config_wf.json"
FAMILY = "NNPredict"


def _paths():
    for p in (str(STRAT), str(STRAT / "evaluation"), str(STRAT / FAMILY)):
        if p not in sys.path:
            sys.path.insert(0, p)


@register("nnpredict")
class NNPredictAdapter:
    """Also the base of the NNNC / NNMT adapters (same BaseNNStrategy pipeline): they override `family`, `spec`,
    `fold_predictions`, `_labels` and `warmup`."""
    name = "nnpredict"
    version = "1"
    family = FAMILY
    replay_min_days = 2

    def __init__(self):
        _paths()
        self._ctx = {}
        self._unscaled = {}

    # ----------------------------------------------------------------- strategy access
    def _context(self, cls: str, config: str):
        if cls not in self._ctx:
            from pick_threshold import _load_fold_context

            self._ctx[cls] = _load_fold_context(cls, self.family, config)
        return self._ctx[cls]

    def _config(self, plan: dict) -> str:
        return plan.get("config", CONFIG_DEFAULT)

    def _any_fold_class(self, plan: dict) -> str:
        self.ensure_fold_classes(plan)
        return plan["folds"][-1]["strategy_class"]

    # ----------------------------------------------------------------- contract
    def spec(self, plan: dict) -> ModelSpec:
        strat, _ = self._context(self._any_fold_class(plan), self._config(plan))
        h = self._horizon(strat)
        cols = tuple(self._input_columns(plan))
        return ModelSpec(family=self.name, model_class=plan["base_strategy"], plan=plan["run_id"], task="regression",
                         horizon=h, heads=("predict_gain",), input_columns=cols,
                         extra={"input_set": getattr(strat, "INPUT_SET", None),
                                "startup_candle_count": int(strat.startup_candle_count)})

    def _horizon(self, strat) -> int:
        return int(getattr(strat, "TARGET_H", getattr(strat, "HORIZON", 0)))

    def _labels(self, strat, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """{head: the strategy's own training target} on a frame built like training builds it."""
        return {"predict_gain": np.asarray(strat.get_training_labels(df.copy()), float)}

    def ensure_fold_classes(self, plan: dict) -> None:
        from run_folds import generate_fold

        params = None
        if plan.get("params_snapshot"):
            snap = Path(plan["params_snapshot"])
            snap = snap if snap.is_absolute() else ROOT / snap
            params = json.loads(snap.read_text())
        for f in plan["folds"]:
            if not (STRAT / self.family / f"{f['strategy_class']}.py").exists():
                generate_fold(f, plan["base_strategy"], self.family, params)

    def pairs(self, plan: dict) -> list[str]:
        _, cfg = self._context(self._any_fold_class(plan), self._config(plan))
        return list(cfg["exchange"]["pair_whitelist"])

    def model_key(self, plan: dict, fold: dict) -> str:
        loc = self._location(plan, fold)
        return f"{loc.prefix}__{loc.hash}"

    def _location(self, plan: dict, fold: dict):
        from evaluation.fingerprint import load_config, load_strategy_class
        from Framework import ModelKey as MK

        cls = load_strategy_class(fold["strategy_class"])
        cfgp = Path(self._config(plan))
        return MK.locate_for(cls, load_config(cfgp if cfgp.is_absolute() else ROOT / cfgp), fold["strategy_class"])

    def fold_predictions(self, plan: dict, fold: dict, timerange: str | None = None) -> pd.DataFrame:
        from research.nnnc_framework.signals import fold_table

        t = fold_table(fold["strategy_class"], timerange or fold["test_timerange"], family=self.family)
        return pd.DataFrame({"date": pd.to_datetime(t["date"], utc=True), "pair": t["pair"],
                             "pred__predict_gain": t["predict_gain"].to_numpy(float),
                             "candidate": t["enter_long"].astype(bool).to_numpy()})

    def fold_replay(self, plan: dict, fold: dict, n_bars: int) -> pd.DataFrame:
        """the first bars of the test window, same load start and warm-up as the full pass (only the end differs)."""
        start = pd.Timestamp(fold["test_start"])
        days = max(self.replay_min_days, math.ceil(n_bars / 96) + 1)
        tr = f"{start:%Y%m%d}-{start + pd.Timedelta(days=days):%Y%m%d}"
        return self.fold_predictions(plan, fold, tr)

    def frame(self, pair: str) -> pd.DataFrame:
        return self._frame(pair).copy()

    @cache  # noqa: B019 -- one adapter instance per run
    def _frame(self, pair: str) -> pd.DataFrame:
        from utils.DataframePopulator import DatasetType

        strat = self._frame_strat
        strat.iteration_init()               # what populate_indicators does first (creates the populator)
        strat.training_needed = False        # never trains
        from freqtrade.data.history import load_pair_history

        # freqtrade's own loader (missing candles filled), exactly as training / backtests / signals see the data;
        # reading the raw feather instead mis-aligns h-bar labels and returns around data gaps (found by T021)
        cfg = self._frame_cfg
        df = load_pair_history(pair, cfg["timeframe"], Path(cfg["datadir"]), fill_up_missing=True,
                               data_format=cfg.get("dataformat_ohlcv", "feather"))
        df = strat.check_precision_columns(df)
        strat.curr_pair = pair               # as populate_indicators sets it (per-pair input mixins read it)
        df = strat.dataframePopulator.add_indicators(df, dataset_type=DatasetType.MINIMAL)
        df = strat.add_additional_indicators(df)
        self._unscaled[pair] = df            # the inputs before scaling (scaler refit for non-indicator inputs)
        lab = self._labels(strat, df)
        X = strat.scale_dataframe(df.copy())
        out = df[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
        out = pd.concat([out, X.reset_index(drop=True)], axis=1)
        for head, v in lab.items():
            out[f"__label__{head}"] = v
        return out

    def _input_columns(self, plan: dict) -> list[str]:
        strat, cfg = self._context(self._any_fold_class(plan), self._config(plan))
        self._frame_strat, self._frame_cfg = strat, cfg
        probe = self._frame(self.pairs(plan)[0])
        return [c for c in probe.columns
                if c not in ("date", "open", "high", "low", "close", "volume") and not c.startswith("__label__")]

    def label(self, df: pd.DataFrame, head: str) -> np.ndarray:
        return df[f"__label__{head}"].to_numpy(float)

    def trained_label_agreement(self, plan: dict, folds) -> float:
        """the adapter's full-history label vs the label the strategy computes on data loaded the way training loads
        it (the latest scored fold's train timerange with startup candles), on the bars both cover."""
        from freqtrade.configuration import TimeRange
        from freqtrade.data import history

        f = max(folds, key=lambda x: x.train_end)
        strat, cfg = self._context(f.raw["strategy_class"], self._config(plan))
        tr = TimeRange.parse_timerange(f.raw["train_timerange"])
        data = history.load_data(datadir=cfg["datadir"], pairs=cfg["exchange"]["pair_whitelist"],
                                 timeframe=cfg["timeframe"], timerange=tr, startup_candles=strat.startup_candle_count,
                                 data_format=cfg.get("dataformat_ohlcv", "feather"))
        same = total = 0
        from utils.DataframePopulator import DatasetType

        strat.iteration_init()
        strat.training_needed = False
        for pair, df in data.items():
            df = strat.check_precision_columns(df)
            df = strat.dataframePopulator.add_indicators(df, dataset_type=DatasetType.MINIMAL)
            df = strat.add_additional_indicators(df)
            full = self._frame(pair)
            for head, v in self._labels(strat, df).items():
                a = pd.Series(v, index=pd.to_datetime(df["date"], utc=True))
                b = pd.Series(full[f"__label__{head}"].to_numpy(float), index=pd.to_datetime(full["date"], utc=True))
                j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
                # the last horizon bars of a training slice cannot see their future: training masks/zeros them
                j = j.iloc[: max(0, len(j) - self._label_trim(strat))]
                ok = np.isclose(j["a"], j["b"], atol=1e-6) | (j["a"].isna() & j["b"].isna())
                same += int(ok.sum())
                total += len(j)
        return round(same / total, 6) if total else float("nan")

    def _label_trim(self, strat) -> int:
        return int(getattr(strat, "TARGET_H", 0))

    def scaler_provenance(self, plan: dict, fold: dict) -> list[dict]:
        from Framework import ModelKey as MK

        loc = self._location(plan, fold)
        man = json.loads(MK.manifest_path(loc).read_text())
        files = man.get("key", {}).get("files", {}) if isinstance(man.get("key"), dict) else {}
        storage = STRAT / "saved_data"
        out = []
        for name, h in files.items():
            if name != "main_scaler":
                out.append({"kind": "other", "file": name, "hash": h, "shared": True, "fit_span": None})
                continue
            sc_name = man["key"].get("attributes", {}).get("main_scaler_name", "main_scaler") \
                if isinstance(man["key"].get("attributes"), dict) else "main_scaler"
            with (storage / f"{sc_name}.pkl").open("rb") as fh:
                sc = pickle.load(fh)  # noqa: S301 -- our own saved_data artefact
            span_p = storage / f"{sc_name}.fitspan.json"
            fc, fs = self._fold_refit(sc, fold, plan)
            out.append({"kind": "fixed_input_scaler", "file": f"{sc_name}.pkl", "hash": h,
                        "hash_matches_current": MK.file_sha(storage / f"{sc_name}.pkl") == h,
                        "shared": sc_name == "main_scaler",
                        "fit_span": json.loads(span_p.read_text()) if span_p.exists() else None,
                        "columns": list(sc.feature_names_in_), "center": sc.center_.tolist(),
                        "scale": sc.scale_.tolist(), "fold_center": fc, "fold_scale": fs})
        return out

    def _fold_refit(self, sc, fold: dict, plan: dict):
        from research.model_check.scaler_shift import pooled, ts
        from sklearn.preprocessing import RobustScaler

        cols = list(sc.feature_names_in_)
        if getattr(self, "_pooled", None) is None:
            try:
                self._pooled = pooled(cols)          # indicator inputs: built as CreateScalers builds the global
            except KeyError:                         # other inputs (e.g. raw price features): the strategy's own
                self._input_columns(plan)            # frames before scaling, cleaned as FeatureNormalizer
                parts = []
                for pair in self.pairs(plan):
                    self._frame(pair)
                    u = self._unscaled[pair]
                    parts.append(u[cols].replace([np.inf, -np.inf], 0).fillna(0)
                                 .assign(date=pd.to_datetime(u["date"], utc=True).to_numpy()))
                self._pooled = pd.concat(parts, ignore_index=True)
        d = self._pooled
        a, b = fold["train_timerange"].split("-")
        r = RobustScaler(quantile_range=sc.quantile_range).fit(d.loc[(d.date >= ts(a)) & (d.date <= ts(b, True)), cols])
        return r.center_.tolist(), r.scale_.tolist()

    def training_records(self, plan: dict, fold: dict) -> dict | None:
        return None          # MLX regressors write no per-epoch history (research.md R7)

    def warmup(self, plan: dict, fold: dict) -> dict:
        from _inputs import NORM_WINDOW

        strat, _ = self._context(self._any_fold_class(plan), self._config(plan))
        return {"inference_startup": int(strat.startup_candle_count), "normaliser_window": int(NORM_WINDOW)}

    def _require(self, ok: bool, msg: str):
        if not ok:
            raise Refused(msg)
