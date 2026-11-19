"""058 input sets and labels: per-pair full-history frames built by a provider strategy's OWN steps (the 057 adapters'
frame path: freqtrade's loader with missing candles filled, DataframePopulator MINIMAL, add_additional_indicators),
UNSCALED, cached as parquet. The harness scales per fold (windows.py); production scaling is used only by the gate.

Cache layout: research/flh/cache/inputs/<set>__<hash>/<PAIR>.parquet  (date, OHLCV, input columns)
              research/flh/cache/labels/<label>__<hash>/<PAIR>.parquet (date, y, rf)
The hash covers the provider class's source file, this module, labels.py and the entry's declared params.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
CONFIG = "user_data/strategies/config/config_wf.json"
CACHE = Path(__file__).resolve().parent / "cache"


def _paths() -> None:
    for p in (str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC"), str(STRAT / "NNMT")):
        if p not in sys.path:
            sys.path.insert(0, p)


class Provider:
    """one strategy class used as a frame / label provider (no backtest, never trains)."""

    _ctx: dict = {}

    def __init__(self, cls: str, config: str = CONFIG):
        _paths()
        from pick_threshold import _load_fold_context

        key = (cls, config)
        if key not in Provider._ctx:
            Provider._ctx[key] = _load_fold_context(cls, "NNNC", config)
        self.cls = cls
        self.strat, self.cfg = Provider._ctx[key]
        self.strat.iteration_init()
        self.strat.training_needed = False

    def pairs(self) -> list[str]:
        return list(self.cfg["exchange"]["pair_whitelist"])

    def raw(self, pair: str) -> pd.DataFrame:
        from freqtrade.data.history import load_pair_history

        c = self.cfg
        df = load_pair_history(pair, c["timeframe"], Path(c["datadir"]), fill_up_missing=True,
                               data_format=c.get("dataformat_ohlcv", "feather"))
        return df.reset_index(drop=True)

    def frame(self, raw: pd.DataFrame, pair: str) -> pd.DataFrame:
        from utils.DataframePopulator import DatasetType

        s = self.strat
        df = s.check_precision_columns(raw.copy())
        s.curr_pair = pair
        df = s.dataframePopulator.add_indicators(df, dataset_type=DatasetType.MINIMAL)
        return s.add_additional_indicators(df).reset_index(drop=True)

    def input_columns(self, frame: pd.DataFrame) -> list[str]:
        """the model's input columns, in the order the model sees them (after the strategy's own column selection)"""
        return list(self.strat.scale_dataframe(frame.copy()).columns)

    def labels(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.strat.get_training_labels(frame.copy()), dtype=int)

    def source_hash(self) -> str:
        """the provider's own source file (StrategyResolver loads classes dynamically, so inspect cannot find it)"""
        for fam in ("NNNC", "NNMT", "NNPredict"):
            f = STRAT / fam / f"{self.cls}.py"
            if f.exists():
                return hashlib.sha256(f.read_bytes()).hexdigest()[:12]
        raise FileNotFoundError(f"provider source for {self.cls} not found")


def _code_hash(*parts) -> str:
    h = hashlib.sha256()
    for f in (Path(__file__), Path(__file__).with_name("labels.py")):
        h.update(f.read_bytes())
    h.update(json.dumps(parts, sort_keys=True, default=str).encode())
    return h.hexdigest()[:12]


def xasset_extra(frame: pd.DataFrame, pair: str, pairs: list[str], datadir: str) -> dict:
    """raw8_xa: mt2dxa's 26 cross-asset columns (causal, trailing z-scored)."""
    from _xasset_inputs import xasset_columns

    book = tuple(sorted(p.replace("/", "_") for p in pairs))
    return xasset_columns(frame, datadir, book)


# ------------------------------------------------------------------ input cache
def inputs_dir(name: str) -> tuple[Path, list[str] | None]:
    from research.flh.registry import inputs

    e = inputs(name)
    prov = Provider(e.strategy)
    d = CACHE / "inputs" / f"{name}__{_code_hash(name, e.strategy, prov.source_hash(), getattr(e.extra, '__name__', None))}"
    meta = d / "meta.json"
    return d, (json.loads(meta.read_text())["columns"] if meta.exists() else None)


def build_inputs(name: str, check_causal: bool = True) -> Path:
    from research.flh.registry import inputs

    e = inputs(name)
    d, cols = inputs_dir(name)
    if cols is not None:
        return d
    prov = Provider(e.strategy)
    d.mkdir(parents=True, exist_ok=True)
    cols, first = None, None
    for pair in prov.pairs():
        raw = prov.raw(pair)
        f = prov.frame(raw, pair)
        base = prov.input_columns(f)
        if first is not None and base != first:
            raise RuntimeError(f"input set {name}: {pair}'s columns differ from the first pair's")
        first = base
        out = f[["date", "open", "high", "low", "close", "volume"] + base].copy()
        if e.extra is not None:
            for c, v in e.extra(f, pair, prov.pairs(), str(prov.cfg["datadir"])).items():
                out[c] = np.asarray(v, float)
        cols = [c for c in out.columns if c not in ("date", "open", "high", "low", "close", "volume")]
        out["date"] = pd.to_datetime(out["date"], utc=True)
        out.to_parquet(d / f"{pair.replace('/', '_')}.parquet", index=False)
        print(f"   inputs {name} {pair}: {len(out)} bars x {len(cols)} cols", flush=True)
    if check_causal:
        res = causal_check(name, prov, prov.pairs()[2])
        if not res["pass"]:
            raise RuntimeError(f"input set {name} not causal: {res}")
    (d / "meta.json").write_text(json.dumps({"input_set": name, "provider": e.strategy, "columns": cols}, indent=1))
    return d


def causal_check(name: str, prov: Provider, pair: str, n: int = 3000, k: int = 2000) -> dict:
    """perturb bar k: no input column may change at any bar < k."""
    from research.flh.registry import inputs

    e = inputs(name)
    raw = prov.raw(pair).iloc[-n:].reset_index(drop=True)

    def cols_of(r):
        f = prov.frame(r, pair)
        out = f[prov.input_columns(f)].copy()
        if e.extra is not None:
            # cross-asset columns come from the other symbols' files, not this frame's candles: only the pair-relative
            # ones (rel_ret_*) see the perturbation, and they are causal by construction (diff of past closes)
            for c, v in e.extra(f, pair, prov.pairs(), str(prov.cfg["datadir"])).items():
                out[c] = np.asarray(v, float)
        return out.to_numpy(float)

    a = cols_of(raw)
    p = raw.copy()
    for c in ("open", "high", "low", "close"):
        p.loc[k, c] *= 1.05
    p.loc[k, "volume"] = p.loc[k, "volume"] * 2 + 1
    b = cols_of(p)
    diff = ~np.isclose(a, b, equal_nan=True)
    bad = np.flatnonzero(diff[:k].any(axis=1))
    return {"input_set": name, "pass": len(bad) == 0, "first_changed_before_k": int(bad[0]) if len(bad) else None}


def load_inputs(name: str, pair: str) -> tuple[pd.DataFrame, list[str]]:
    d, cols = inputs_dir(name)
    if cols is None:
        raise FileNotFoundError(f"input cache for {name} missing: run `python -m research.flh build-cache --inputs {name}`")
    return pd.read_parquet(d / f"{pair.replace('/', '_')}.parquet"), cols


# ------------------------------------------------------------------ label cache
def labels_dir(name: str) -> Path:
    from research.flh.registry import label

    e = label(name)
    src = Provider(e.strategy).source_hash() if e.strategy else inspect.getsource(e.fn)
    return CACHE / "labels" / f"{name}__{_code_hash(name, e.strategy, src, e.params, e.row_filter, e.horizon)}"


def build_labels(name: str, selftest: bool = True) -> tuple[Path, dict | None]:
    from research.flh import labels as L
    from research.flh.registry import label

    e = label(name)
    d = labels_dir(name)
    st = None
    if (d / "meta.json").exists():
        return d, json.loads((d / "meta.json").read_text()).get("selftest")
    prov = Provider(e.strategy or "NNNC_A_Raw_Open")         # raw loader only, for function labels
    d.mkdir(parents=True, exist_ok=True)
    for pair in prov.pairs():
        raw = prov.raw(pair)
        y, rf = L.compute(e, raw, pair, prov if e.strategy else None)
        pd.DataFrame({"date": pd.to_datetime(raw["date"], utc=True), "y": y, "rf": rf}).to_parquet(
            d / f"{pair.replace('/', '_')}.parquet", index=False)
        sh = {k: round(float((y == v).mean()), 4) for k, v in (("sell", 0), ("hold", 1), ("buy", 2), ("unknown", -1))}
        print(f"   labels {name} {pair}: {sh}", flush=True)
    if selftest:
        pair = prov.pairs()[2]
        st = L.selftest(e, prov.raw(pair), pair, prov if e.strategy else None)
        print(f"   selftest {name}: {st}", flush=True)
    (d / "meta.json").write_text(json.dumps({"label": name, "selftest": st}, indent=1))
    return d, st


def load_labels(name: str, pair: str) -> pd.DataFrame:
    d = labels_dir(name)
    if not (d / "meta.json").exists():
        raise FileNotFoundError(f"label cache for {name} missing: run `python -m research.flh build-cache --labels {name}`")
    return pd.read_parquet(d / f"{pair.replace('/', '_')}.parquet")
