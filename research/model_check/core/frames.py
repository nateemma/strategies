"""057 model check: the per-pair TrainingFrame and the scored table (data-model.md; FR-003, FR-016b).

TrainingFrame columns: date, pair, persist, fwd_ret, target__<head>, in__<input>, state__<name>
  persist  log(close[t] / close[t - h])                    (persistence baseline)
  fwd_ret  log(close[t + h] / open[t + 1])                 (what a trade entered next bar and held h bars earns)
The scored table = predictions (date, pair, fold_key, pred__<head>, candidate) joined onto it, with era and the
warm-up flag: short_warmup = fewer than `normaliser_window` bars between the inference load start
(test_start - inference_startup bars) and the bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.model_check.core import states as ST
from research.model_check.core.folds import Fold
from research.model_check.core.spec import Adapter, ModelSpec


def pair_frame(adapter: Adapter, spec: ModelSpec, pair: str) -> pd.DataFrame:
    df = adapter.frame(pair)
    h = spec.horizon
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    fwd = np.full(len(df), np.nan)
    fwd[: len(df) - h] = np.log(c[h:] / o[1: len(df) - h + 1])
    out = pd.DataFrame({"date": pd.to_datetime(df["date"], utc=True), "pair": pair,
                        "persist": np.log(c / pd.Series(c).shift(h).to_numpy()), "fwd_ret": fwd})
    for head in spec.heads:
        out[f"target__{head}"] = np.asarray(adapter.label(df, head), float)
    for col in spec.input_columns:
        out[f"in__{col}"] = df[col].to_numpy(float)
    return out, df


def training_frame(adapter: Adapter, spec: ModelSpec, pairs: list[str], state_cfg: dict) -> pd.DataFrame:
    parts, raw = [], {}
    for p in pairs:
        f, df = pair_frame(adapter, spec, p)
        parts.append(f)
        raw[p] = df[["date", "open", "high", "low", "close"]].assign(date=pd.to_datetime(df["date"], utc=True))
    st = ST.compute(raw, state_cfg)
    for name, per_pair in st.items():
        for f, p in zip(parts, pairs, strict=True):
            f[f"state__{name}"] = per_pair[p].to_numpy()
    return pd.concat(parts, ignore_index=True)


def scored_table(preds: pd.DataFrame, train: pd.DataFrame, folds: list[Fold], warmup: dict[str, dict],
                 minutes: int) -> pd.DataFrame:
    era = {f.key: f.era for f in folds}
    start = {f.key: f.test_start for f in folds}
    t = preds.merge(train, on=["date", "pair"], how="left", validate="one_to_one")
    t["era"] = t["fold_key"].map(era)
    sw = np.zeros(len(t), dtype=bool)
    for k, w in warmup.items():
        m = (t["fold_key"] == k).to_numpy()
        win = w.get("normaliser_window")
        if not m.any() or not win:
            continue
        load_start = start[k] - pd.Timedelta(minutes=minutes * int(w["inference_startup"]))
        bars = ((t.loc[m, "date"] - load_start) / pd.Timedelta(minutes=minutes)).to_numpy()
        sw[m] = bars < int(win)
    t["short_warmup"] = sw
    return t
