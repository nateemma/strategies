"""059 built-in registrations: the study's 13 input sets (research R4) and the grid's label kinds.

Strategy-built sets go through research/flh's input cache (each provider strategy's own frame steps; flh's
perturbation check). The other sets read a study's own cached causal output table; their causality is that study's
recorded check (the builder only re-stamps rows to the bar-open convention: a value at row t is known at t's close).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.fld import labels  # noqa: F401  (registers the label kinds)
from research.fld.registry import INPUT_SETS, register_input_set

STRAT_SETS = {  # name: (provider strategy, note)
    "aro24": ("NNNC_A_Raw_Open", "ARO's 24 indicators"),
    "raw8": ("NNNC_ForwardMAE_Raw", "GBR's 8 raw price features"),
    "raw8_xa": ("NNNC_ForwardMAE_Raw", "raw8 + mt2dxa's 26 cross-asset columns"),
    "both32": ("NNNC_NI_B32", "ARO's 24 + raw8 (035 follow-up)"),
    "ni_ms_vr": ("NNNC_NI_MS_VR", "ARO + 035 MS_VR (microstructure variance ratio)"),
    "ni_ms_bv": ("NNNC_NI_MS_BV", "ARO + 035 MS_BV (microstructure bipower variation)"),
    "ni_of_trg": ("NNNC_NI_OF_TRG", "ARO + 035 OF_TRG (order-flow trigger)"),
}


def _flh_register() -> None:
    from research.flh import registry as FR

    FR._builtin_inputs()                                    # keep flh's own built-ins (registers only if empty)
    for name, (strategy, _) in STRAT_SETS.items():
        if name not in FR.INPUTS:
            FR.register_inputs(name, strategy)


def _short(pair: str) -> str:
    return pair.split("/")[0]


# ------------------------------------------------------------------ table-backed builders
def ind045(pair: str, px: pd.DataFrame) -> pd.DataFrame:
    """045's indicator library values that passed 037's truncation test (harvest cache, open-stamped)."""
    from research.indicator_screen import harvest as H
    from research.indicator_voi.extract import value_columns

    f = H.read_cache(pair, value_columns())
    f["date"] = pd.to_datetime(f["date"], utc=True)
    return f.drop(columns=[c for c in ("open", "high", "low", "close", "volume") if c in f.columns])


def _filter_table(path: str, pair: str, drop_levels: bool) -> pd.DataFrame:
    from research.fld import runner as R

    f = pd.read_feather(R.STRAT / path / f"{_short(pair)}.feather")
    f["date"] = pd.to_datetime(f["date"], utc=True)
    warm = f["warmup"].to_numpy(bool) if "warmup" in f else np.zeros(len(f), bool)
    c = f["close"].to_numpy(float)
    out = {"date": f["date"]}
    for col in f.columns:
        if col in ("date", "close", "warmup"):
            continue
        v = f[col].to_numpy(float)
        if drop_levels and col.endswith("_level"):
            with np.errstate(invalid="ignore", divide="ignore"):
                v = np.log(v / c)                           # a price level as a log distance to the close
            col = f"{col}_rel"
        out[col] = np.where(warm, np.nan, v)
    return pd.DataFrame(out)


def sf049(pair: str, px: pd.DataFrame) -> pd.DataFrame:
    """049's state-space filter outputs (research/nonlinear_noisy/results/filters), warm-up rows blank."""
    return _filter_table("research/nonlinear_noisy/results/filters", pair, drop_levels=True)


def dmd050(pair: str, px: pd.DataFrame) -> pd.DataFrame:
    """050's online Koopman / DMD outputs and baselines (research/koopman_dmd/results/series), warm-up blank."""
    return _filter_table("research/koopman_dmd/results/series", pair, drop_levels=False)


def np051(pair: str, px: pd.DataFrame) -> pd.DataFrame:
    """051's causal market-regime table (open-stamped, known at close; daily values from D+1). The perp taker ratio
    (L6) is excluded as in 051 (blank in early 2022)."""
    from research.fld import runner as R

    f = pd.read_feather(R.STRAT / "research/nonprice_gate/results/regime.feather")
    f["date"] = pd.to_datetime(f["date"], utc=True)
    return f.drop(columns=[c for c in f.columns if c.startswith("taker_alt")])


def depth053(pair: str, px: pd.DataFrame) -> pd.DataFrame:
    """053's UM bookDepth features (results/hist_depth.feather, stamped at bar CLOSE -> re-stamped to the open):
    own D1 / D2, market D3, BTC D4."""
    from research.fld import runner as R

    f = pd.read_feather(R.STRAT / "research/depth_gate/results/hist_depth.feather")
    f["date"] = pd.to_datetime(f["date"], utc=True) - pd.Timedelta(minutes=15)
    a = _short(pair)
    cols = [c for c in (f"{a}_D1", f"{a}_D2", "D3_mkt", "D4_btc") if c in f.columns]
    return f[["date"] + cols].rename(columns={f"{a}_D1": "D1_own", f"{a}_D2": "D2_own"})


_STRATS: dict = {}


def _strategy_frame(cls: str, family: str, pair: str, px: pd.DataFrame) -> pd.DataFrame:
    """a strategy's own frame steps and model input columns, for a family research/flh's Provider does not load
    (Provider resolves NNNC classes only; editing it would re-key every flh cache)."""
    import sys

    from research.flh.inputs import CONFIG, STRAT, _paths

    _paths()
    if cls not in _STRATS:
        if str(STRAT / family) not in sys.path:
            sys.path.insert(0, str(STRAT / family))
        from pick_threshold import _load_fold_context

        strat, _ = _load_fold_context(cls, family, CONFIG)
        strat.iteration_init()
        strat.training_needed = False
        _STRATS[cls] = strat
    from utils.DataframePopulator import DatasetType

    s = _STRATS[cls]
    df = s.check_precision_columns(px[["date", "open", "high", "low", "close", "volume"]].copy())
    s.curr_pair = pair
    df = s.dataframePopulator.add_indicators(df, dataset_type=DatasetType.MINIMAL)
    df = s.add_additional_indicators(df).reset_index(drop=True)
    cols = list(s.scale_dataframe(df.copy()).columns)
    out = df[cols].copy()
    out.insert(0, "date", df["date"].to_numpy())
    return out


def raw16(pair: str, px: pd.DataFrame) -> pd.DataFrame:
    """the NNPredict tgt_raw16 model's inputs (NNP_TGT_RAW16's own frame steps), unscaled."""
    return _strategy_frame("NNP_TGT_RAW16", "NNPredict", pair, px)


TABLE_SETS = {
    "raw16": (raw16, "the NNPredict tgt_raw16 model's inputs"),
    "ind045": (ind045, "045 indicator library (037 truncation-passed value columns)"),
    "sf049": (sf049, "049 state-space filters"),
    "dmd050": (dmd050, "050 Koopman / DMD"),
    "np051": (np051, "051 non-price regime table (funding, basis, OI, long/short, F&G, stablecoins, macro)"),
    "depth053": (depth053, "053 UM order-book depth, 2023-01 .. 2026-09"),
}

if "aro24" not in INPUT_SETS:
    _flh_register()
    for _n, (_s, _note) in STRAT_SETS.items():
        register_input_set(_n, provider=_n, note=_note)
    for _n, (_b, _note) in TABLE_SETS.items():
        register_input_set(_n, builder=_b, note=_note)
