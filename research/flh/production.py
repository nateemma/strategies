"""058 production mode (the reproduction gate only, research R3): train and infer exactly as run_folds does, without
freqtrade's backtest loop.

  frames     freqtrade's `history.load_data` over the fold's timerange + startup candles (missing candles filled), each
             pair through populate_indicators' own steps (check_precision_columns, MINIMAL indicators,
             add_additional_indicators, add_debug_indicators, get_training_labels), whitelist order, then
             add_sequential_index — as BaseNNStrategy.populate_indicators / TrainingEngine.maybe_train
  training   the strategy's own TrainingEngine.train_model(frames, labels, classifier, pair_names) — split, row filter,
             class weights, shuffle 42, focal loss, val_mcc early stop, all inherited — with the classifier's weight
             path redirected into research/flh/runs/<gate>/<fold>/ (never saved_data/models, never a shared /tmp stem)
  inference  the strategy's own scale_dataframe -> df_to_tensor(tensor_method) -> classifier.predict on frames loaded
             over the test timerange + startup; p_buy = softmax column BUY; each pair's first startup_candle_count loaded
             rows unscored, as backtesting's trim_dataframes
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

BUY = 2


def strategy(fold_class: str):
    from research.flh.inputs import Provider

    return Provider(fold_class).strat, Provider(fold_class).cfg


def load(strat, cfg, timerange: str) -> dict[str, pd.DataFrame]:
    from freqtrade.configuration import TimeRange
    from freqtrade.data import history

    return history.load_data(datadir=Path(cfg["datadir"]), pairs=cfg["exchange"]["pair_whitelist"],
                             timeframe=cfg["timeframe"], timerange=TimeRange.parse_timerange(timerange),
                             startup_candles=strat.startup_candle_count,
                             data_format=cfg.get("dataformat_ohlcv", "feather"))


def frames(strat, cfg, data: dict) -> tuple[list[str], list[pd.DataFrame], list]:
    from utils.DataframePopulator import DatasetType

    pairs = [p for p in cfg["exchange"]["pair_whitelist"] if p in data and len(data[p])]
    strat.iteration_init()
    fr, lab = [], []
    for pair in pairs:
        strat.curr_pair = pair
        df = strat.check_precision_columns(data[pair].copy())
        df = strat.dataframePopulator.add_indicators(df, dataset_type=DatasetType.MINIMAL)
        df = strat.add_additional_indicators(df)
        df = strat.add_debug_indicators(df)
        y = strat.get_training_labels(df)
        df["%train_labels"] = y
        fr.append(df)
        lab.append(y)
    return pairs, strat.add_sequential_index(fr), lab


def classifier(strat, n_features: int, weights_path: Path):
    clf = strat.get_classifier(strat.get_classifier_type(), "flh", strat.seq_len, n_features)
    clf.set_model_path(str(weights_path))
    clf.set_batch_size(strat.batch_size)
    return clf


def retrain(fold: dict, out: Path, seed: int = 1):
    """production training of one fold into `out` (weights named by the fold so the /tmp checkpoint stem is unique)"""
    os.environ["MLX_SEED"] = str(seed)
    strat, cfg = strategy(fold["strategy_class"])
    data = load(strat, cfg, fold["train_timerange"])
    pairs, fr, lab = frames(strat, cfg, data)
    out.mkdir(parents=True, exist_ok=True)
    clf = classifier(strat, strat.get_normalized_size(fr[0]), out / f"flhgate_{fold['fold_id']}.keras")
    strat._model_location = None                     # no model-key manifest / index for the harness copy
    strat.train_model(fr, lab, clf, pair_names=pairs)
    return clf, {"epochs_run": int(getattr(clf, "epochs_run", 0)), "best_epoch": int(getattr(clf, "best_epoch", 0)),
                 "row_filter": getattr(strat, "_row_filter_report", None)}


def production_weights(fold: dict, plan: dict) -> Path:
    from research.model_check.adapters.nnnc import NNNCAdapter

    return Path(NNNCAdapter()._location(plan, fold).path)


def infer(fold: dict, clf=None, weights: Path | None = None, timerange: str | None = None,
          test_end: str | None = None) -> pd.DataFrame:
    """p_buy on the fold's test window (or `timerange`) by the strategy's own inference path; `clf` = a trained
    classifier, or `weights` = a saved weights file to load (lazily, on the first predict)"""
    strat, cfg = strategy(fold["strategy_class"])
    tr = timerange or fold["test_timerange"]
    data = load(strat, cfg, tr)
    pairs, fr, _ = frames(strat, cfg, data)
    if clf is None:
        clf = classifier(strat, strat.get_normalized_size(fr[0]), Path(weights))
    t0 = pd.Timestamp(fold["test_start"], tz="UTC")
    t1 = pd.Timestamp(test_end or fold["test_end"], tz="UTC")
    out = []
    for pair, df in zip(pairs, fr):
        x = strat.dataframeUtils.df_to_tensor(strat.scale_dataframe(df.copy()), strat.seq_len,
                                              method=strat.tensor_method)
        p = np.asarray(clf.predict(x), float)
        d = pd.to_datetime(df["date"], utc=True)
        # backtesting's trim_dataframes drops each pair's first startup_candle_count rows of the loaded frame; for a pair
        # whose data starts inside the window (e.g. a relisting) those rows are test bars, unscored by run_folds
        m = ((d >= t0) & (d < t1)).to_numpy() & (np.arange(len(df)) >= strat.startup_candle_count)
        out.append(pd.DataFrame({"date": d[m].to_numpy(), "pair": pair, "p_buy": p[m, BUY]}))
    return pd.concat(out, ignore_index=True)
