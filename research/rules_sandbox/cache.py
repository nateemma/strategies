"""Score tables, bars and transition weights for the sandbox (feature 042, contract C1).

Reading (`load_table`, `load_bars`, `load_tr_weights`) needs no freqtrade. Building (`score`, `tail`, `build-bars`,
`tr-weights`) does, and only `score` and `tail` run inference: one MLX job at a time, one fold per process.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.cache build-bars
    ... cache tr-weights --root transition_v2 --plan mt2b
    ... cache score --source ARO --seed 2 --one         exit 3 while more folds remain
    ... cache score --source MT2B --seed 1 --startup --one
    ... cache tail --source ARO --seed 1 --fold f00
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.exit_coupling import paths as P
from research.rules_sandbox import manifest as M

STRAT = M.STRAT
FOLDS = STRAT / "evaluation" / "folds"
BARS = M.DATA / "bars"
TR = M.DATA / "tr_weights"
#: the last walk-forward fold's end; bars after it are the forward window screens never read (FR-032)
LAST_TEST_END = pd.Timestamp("2026-09-07", tz="UTC")


class CacheRefused(ValueError):
    pass


#: table source -> (plan per seed, family, class of each fold from that plan). Several books share a source.
SOURCES = {
    "ARO": {"family": "NNNC", "plans": {1: "wf_aro_g24", 2: "wf_aro_g24"}, "suffix": {1: "", 2: "_s2"}},
    # the ARO weights at the gate arms' 4096-bar startup: the sw_aro_* fold classes predate model keys and cannot locate
    # weights in strict mode, and only the warm-up differs; the level test on sw_aro_gateoff checks this table
    "SW_ARO_GATEOFF": {"family": "NNNC", "plans": {1: "wf_aro_g24"}, "suffix": {1: ""}, "startup_candle_count": 4096},
    "MT2B": {"family": "NNMT", "plans": {1: "mt2b", 2: "mt2b_s2", 3: "mt2b_s3"}, "suffix": {1: "", 2: "", 3: ""}},
    "Y22B": {"family": "NNMT", "plans": {1: "y22b", 2: "y22b_s2"}, "suffix": {1: "", 2: ""}},
}


def path_for(source: str, fold: str, seed: int, window: str = "test") -> Path:
    """Where a table lives: existing tables stay where they are; new ones go under the data root."""
    if window == "test":
        if source == "ARO" and seed == 1:
            return M.SIG / f"ARO_{fold}.parquet"
        if source == "MT2B":
            return M.SIG / f"MT2B_{fold}.parquet" if seed == 1 else M.BEAR / f"wf_s{seed}_{fold}_model.parquet"
        if source == "Y22B":
            return M.BEAR / (f"2022_{fold}_model.parquet" if seed == 1 else f"2022_s{seed}_{fold}_model.parquet")
    return M.TABLES / f"{source}_s{seed}_{fold}{'' if window == 'test' else '_' + window}.parquet"


_checked: dict = {}


def load_table(source: str, fold: str, seed: int, window: str = "test", expected_key: str | None = None,
               path: Path | None = None) -> pd.DataFrame:
    """A verified table. Raises CacheRefused rather than serve anything unproven (FR-002, FR-004, FR-032)."""
    p = Path(path) if path is not None else path_for(source, fold, seed, window)
    tid = str(p) if path is not None or not p.resolve().is_relative_to(STRAT.resolve()) and not p.resolve().is_relative_to(M.DATA) else M.table_id(p)
    if not p.is_file():
        raise CacheRefused(f"{source} {fold} seed {seed} {window}: no table at {p}; never substituted, score it first")
    m = M.load()
    entry = m.get(tid)
    if entry is None:
        raise CacheRefused(f"{tid}: no manifest entry")
    df = pd.read_parquet(p)
    if tid not in _checked:
        try:
            M.check_table(tid, df, entry)
        except M.TableMismatch as e:
            raise CacheRefused(str(e)) from e
        _checked[tid] = True
    if not entry.get("model_key"):
        raise CacheRefused(f"{tid}: null model key ({entry.get('model_key_note')}); cannot serve a screen")
    if expected_key is not None and entry["model_key"] != expected_key:
        raise CacheRefused(f"{tid}: model key {entry['model_key']} differs from the book's {expected_key}")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    if window == "test" and source != "Y22B" and (df["date"] > LAST_TEST_END).any():
        raise CacheRefused(f"{tid}: holds bars after {LAST_TEST_END:%Y-%m-%d}, the forward window screens never read")
    return df


@lru_cache(maxsize=64)
def load_bars(pair: str) -> tuple:
    """(paths.Bars, volume, dates as datetime64[ns] UTC-naive) from the build-bars snapshot."""
    f = BARS / f"{pair.replace('/', '_')}.npz"
    if not f.is_file():
        raise CacheRefused(f"{pair}: no bars at {f}; run cache build-bars")
    z = np.load(f)
    return (P.Bars(open=z["open"], high=z["high"], low=z["low"], close=z["close"], atr=z["atr"], rvol=z["rvol"], gm=z["gm"]),
            z["volume"], z["dates"].astype("datetime64[ns]"))


@lru_cache(maxsize=64)
def load_ticks(pair: str) -> np.ndarray | None:
    """Freqtrade's backtest price tick per bar (get_tick_size_over_time); None for bars built without it."""
    f = BARS / f"{pair.replace('/', '_')}.npz"
    z = np.load(f) if f.is_file() else None
    return z["tick"] if z is not None and "tick" in z.files else None


@lru_cache(maxsize=4)
def load_volreg() -> pd.Series:
    f = BARS / "volreg.parquet"
    if not f.is_file():
        raise CacheRefused(f"no {f}; run cache build-bars")
    s = pd.read_parquet(f)["volreg"]
    s.index = pd.to_datetime(s.index, utc=True)
    return s


def load_tr_weights(root: str, cutoff: str) -> pd.DataFrame:
    f = TR / f"{root}_{cutoff}.parquet"
    if not f.is_file():
        raise CacheRefused(f"no transition weights at {f}; run cache tr-weights")
    df = pd.read_parquet(f)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    # folds sharing a stand-in (the 2022 quarters) overlap on their shared boundary bar
    return df.sort_values(["pair", "date"]).drop_duplicates(["pair", "date"], keep="last")


# ------------------------------------------------------------------------------------------- building (freqtrade)

def whitelist() -> list:
    from research.indicator_screen import harvest as H

    return list(H.base_config()["exchange"]["pair_whitelist"])


def _ticks(df: pd.DataFrame) -> np.ndarray:
    """Backtesting.price_pair_prec: per month, 1 / 10**(max significant digits of the month's OHLC), read as of each bar."""
    from freqtrade.data.btanalysis import get_tick_size_over_time

    monthly = get_tick_size_over_time(df[["date", "open", "high", "low", "close"]].copy())
    return monthly.reindex(pd.DatetimeIndex(df["date"]), method="ffill").to_numpy(float)


def build_bars() -> int:
    from research.clfstudy.data import load_pair
    from research.exit_coupling import feasibility as F
    from utils import RegimeState as RS

    BARS.mkdir(parents=True, exist_ok=True)
    pairs = whitelist()
    frames = {}
    for p in pairs:
        b, dates = F.bars_for(p)
        df = load_pair(p)
        frames[p] = df
        np.savez(BARS / f"{p.replace('/', '_')}.npz", open=b.open, high=b.high, low=b.low, close=b.close, atr=b.atr,
                 rvol=b.rvol, gm=b.gm, volume=df["volume"].to_numpy(float), tick=_ticks(df),
                 dates=dates.tz_localize(None).to_numpy("datetime64[ns]"))
        print(p, len(dates), flush=True)
    RS.volreg(frames).sort_index().to_frame("volreg").to_parquet(BARS / "volreg.parquet")
    return 0


def build_tr_weights(root: str, plan: str, startup: int = 64) -> int:
    """TrScaleMixin's stake weight per (pair, date), from the fitted stand-in (no MLX): 4/3 on P(UP) high, 2/3 on P(DOWN)
    high, 1 on both or neither. As TransitionSignalMixin._tr_probs does in a backtest: one store per run, updated with the
    run's own candles (test window + startup) before the history is read, which matters where local history starts late."""
    sys.path[:0] = [str(STRAT / "NNNC"), str(STRAT / "NNMT")]
    import _transition_standin as TS
    from freqtrade.configuration import TimeRange
    from freqtrade.data import history

    from research.indicator_screen import harvest as H
    from utils.CloseHistoryStore import CloseHistoryStore

    TR.mkdir(parents=True, exist_ok=True)
    cfg = H.base_config()
    cells = ("up_pair_96", "down_pair_672")
    q, weights = 80.0, (4.0 / 3.0, 2.0 / 3.0)
    p = json.loads((FOLDS / f"plan_{plan}.json").read_text())
    allfolds: dict = {}
    for f in p["folds"]:
        allfolds.setdefault(f["train_timerange"].split("-")[1], []).append(f)
    art = TS.ARTIFACTS.parent / root
    fmt = cfg.get("dataformat_ohlcv", "feather")
    pairs = list(cfg["exchange"]["pair_whitelist"])
    for cutoff, folds in allfolds.items():
        st = TS.StandIn(cutoff, root=art)
        rows = []
        for f in folds:
            store = CloseHistoryStore(cfg["datadir"], cfg["timeframe"], fmt, persist_dir=None, keep_bars=None)
            tr = TimeRange.parse_timerange(f["test_timerange"])
            data = history.load_data(datadir=cfg["datadir"], pairs=[*pairs, TS.CONTEXT_PAIR], timeframe=cfg["timeframe"], timerange=tr,
                                     startup_candles=startup, fail_without_data=False, data_format=fmt,
                                     candle_type=cfg.get("candle_type_def", "spot"))
            btc = data.get(TS.CONTEXT_PAIR)
            for pair in pairs:
                df = data.get(pair)
                if df is None or df.empty or btc is None or btc.empty:
                    continue
                store.update(pair, df)
                store.update(TS.CONTEXT_PAIR, btc)
                first = pd.Timestamp(df["date"].iloc[0])
                hp, hb = store.series(pair, first), store.series(TS.CONTEXT_PAIR, first)
                if hp is None or hb is None:
                    continue
                dates = pd.Series(df["date"].to_numpy()).reset_index(drop=True)
                X, tradeable = TS.history_features(hp, hb, dates, decimals=st.decimals, window=None)
                up = np.nan_to_num(st.predict(cells[0], X, tradeable), nan=-np.inf) >= st.threshold(cells[0], q)
                dn = np.nan_to_num(st.predict(cells[1], X, tradeable), nan=-np.inf) >= st.threshold(cells[1], q)
                w = np.ones(len(dates))
                w[up & ~dn] = weights[0]
                w[dn & ~up] = weights[1]
                rows.append(pd.DataFrame({"date": pd.to_datetime(dates, utc=True).values, "pair": pair, "weight": w}))
        pd.concat(rows, ignore_index=True).to_parquet(TR / f"{root}_{cutoff}.parquet")
        print(root, cutoff, flush=True)
    return 0


def _fold_class(source: str, seed: int, f: dict) -> str:
    return f["strategy_class"] + SOURCES[source]["suffix"].get(seed, "")


def _table(cls: str, timerange: str, family: str, keep_startup: bool, startup_candles: int | None = None) -> pd.DataFrame:
    import freqtrade.data.converter as C
    import pick_threshold as PT

    from research.head_sizer import signals as HSS
    from research.nnnc_framework.signals import fold_table

    HSS._no_transition()
    load_context = PT._load_fold_context
    if startup_candles is not None:
        def with_startup(*a, **k):
            strat, cfg = load_context(*a, **k)
            strat.startup_candle_count = startup_candles
            return strat, cfg
        PT._load_fold_context = with_startup
    orig = C.trim_dataframe
    if keep_startup:
        C.trim_dataframe = lambda df, tr, *, df_date_col="date", startup_candles=0: df  # keep the startup rows
    try:
        return fold_table(cls, timerange, family)
    finally:
        C.trim_dataframe = orig
        PT._load_fold_context = load_context


def _record(p: Path, t: pd.DataFrame, cls: str, seed: int, key: str | None, timerange: str, window: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(p)
    m = M.load()
    m[M.table_id(p)] = M.entry_for(t, cls=cls, seed=seed, model_key=key, timerange=timerange, window=window,
                                   note=None if key else "no arm record holds this class's key")
    M.save(m)


def model_key_of(cls: str, plan_tag: str | None = None) -> str | None:
    """The class's model key hash, resolved as the strategy resolves it (never trains)."""
    from evaluation.fingerprint import load_strategy_class
    from Framework import ModelKey as MK
    from research.indicator_screen import harvest as H

    return MK.locate_for(load_strategy_class(cls), H.base_config(), cls).hash


def score(source: str, seed: int, startup: bool, one: bool, fold: str | None = None) -> int:
    spec = SOURCES[source]
    plan = json.loads((FOLDS / f"plan_{spec['plans'][seed]}.json").read_text())
    window = "startup" if startup else "test"
    for f in plan["folds"]:
        fid = f["fold_id"]
        if fold and fid != fold:
            continue
        dest = path_for(source, fid, seed, window)
        if dest.is_file() and not fold:
            continue
        cls = _fold_class(source, seed, f)
        t = _table(cls, f["test_timerange"], spec["family"], startup, spec.get("startup_candle_count"))
        t["date"] = pd.to_datetime(t["date"], utc=True)
        a = pd.Timestamp(f["test_start"], tz="UTC")
        key = model_key_of(cls, plan["run_id"])
        if startup:
            test = t[t["date"] >= a].reset_index(drop=True)
            ref = path_for(source, fid, seed, "test")
            if ref.is_file():
                d = _max_diff(test, pd.read_parquet(ref))
                print(f"{cls} test rows vs existing table: max |diff| {d:.2e}", flush=True)
                if not d <= 1e-6:
                    raise SystemExit(f"{cls}: this pass's test rows differ from the table ({d:.2e}): not written")
            t = t[t["date"] < a].reset_index(drop=True)
        _record(dest, t, cls, seed, key, f["test_timerange"], window)
        print(source, seed, fid, window, len(t), "rows", flush=True)
        if one:
            return 3
    return 0


def _max_diff(new: pd.DataFrame, ref: pd.DataFrame) -> float:
    ref = ref.assign(date=pd.to_datetime(ref["date"], utc=True))
    new = new.assign(date=pd.to_datetime(new["date"], utc=True))
    cols = [c for c in ref.columns if c.startswith("p_") and c in new.columns and ref[c].notna().any()]
    if not cols:
        raise ValueError("no score column in common to compare")
    m = ref[["pair", "date", *cols]].merge(new[["pair", "date", *cols]], on=["pair", "date"], how="left", suffixes=("_ref", ""))
    worst = 0.0
    for c in cols:
        a, b = m[c].to_numpy(float), m[f"{c}_ref"].to_numpy(float)
        if (np.isnan(a) != np.isnan(b)).any():  # a score present on one side only is a difference, not a skip
            return float("inf")
        worst = max(worst, float(np.nanmax(np.abs(a - b))))
    return worst


def tail(source: str, seed: int, fold: str) -> int:
    from research.head_sizer import signals as HSS
    from research.indicator_screen import harvest as H
    from research.nnmt2.pick_mt2t import tail_rows

    HSS._no_transition()
    spec = SOURCES[source]
    plan = json.loads((FOLDS / f"plan_{spec['plans'][seed]}.json").read_text())
    f = next(x for x in plan["folds"] if x["fold_id"] == fold)
    cls = _fold_class(source, seed, f)
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    fo, ts = HSS.tails(fold, pairs)
    t = HSS.two_pass(cls, spec["family"], fo, fo.train_start)
    rows = tail_rows(t, ts, fo).reset_index(drop=True)
    dest = M.TABLES / f"{source}_s{seed}_{fold}_tail.parquet"
    _record(dest, rows, cls, seed, model_key_of(cls, plan["run_id"]), f"{fo.train_start:%Y%m%d}-{fo.start:%Y%m%d}", "tail")
    print(source, seed, fold, "tail", len(rows), "rows, ending", rows["date"].max(), flush=True)
    return 0


def reproduce(source: str, fold: str, seed: int = 1) -> float:
    spec = SOURCES[source]
    plan = json.loads((FOLDS / f"plan_{spec['plans'][seed]}.json").read_text())
    f = next(x for x in plan["folds"] if x["fold_id"] == fold)
    t = _table(_fold_class(source, seed, f), f["test_timerange"], spec["family"], False, spec.get("startup_candle_count"))
    return _max_diff(t, pd.read_parquet(path_for(source, fold, seed)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-bars", "tr-weights", "score", "tail", "reproduce"])
    ap.add_argument("--source")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fold")
    ap.add_argument("--startup", action="store_true")
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--root", default="transition_v2")
    ap.add_argument("--plan", default="mt2b")
    a = ap.parse_args(argv)
    if a.cmd == "build-bars":
        return build_bars()
    if a.cmd == "tr-weights":
        return build_tr_weights(a.root, a.plan)
    if a.cmd == "score":
        return score(a.source, a.seed, a.startup, a.one, a.fold)
    if a.cmd == "tail":
        return tail(a.source, a.seed, a.fold)
    print(json.dumps({"source": a.source, "fold": a.fold, "seed": a.seed, "max_diff": reproduce(a.source, a.fold, a.seed)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
