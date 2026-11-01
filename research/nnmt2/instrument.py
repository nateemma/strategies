"""041 T013: NNMT2 instrument on one fold's training window (no training; specs/041 User Story 1, SC-001).

Indicators come from the fold's NNMT_LR_RI class (MT_LR_RI_fNN: NNMT2_LR_RI has the same inputs, and NNMT_LR_RI's
weights exist, so populate_indicators never trains). On all 10 config_wf pairs:
  - trading label: NNMT2_LR_RI.get_training_labels == NNMT_LR_RI.get_training_labels, row for row;
  - vx heads: equal to the vx study's labels (_vx_labels on the cache's candles) on every shared bar with a full
    horizon; exactly 2 classes per pair; positive rate within 0.35-0.45 pooled over the pairs on volume > 0 bars
    (k_H's calibration population; per pair and all-bar rates are reported);
  - signal: buy == the 037 cache's label:tb_buy; sell == an independent labels_triple_barrier_sell(48, pt 0.05,
    sl 0.02) on the cache's closes, sell-over-buy applied; the frame's last 48 bars excluded from both;
  - model key distinct from NNMT_LR_RI / _AH / _VX; gradient cut on a real-width input.
Writes research/nnmt2/instrument_<fold>.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.instrument --fold f00
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT"), str(STRAT / "NNNC")]
os.environ.setdefault("FT_MODEL_EVAL_STRICT", "1")

HERE = Path(__file__).resolve().parent
CONFIG = "user_data/strategies/config/config_wf.json"


def _frames(cls: str, timerange: str, pairs: list[str]):
    from freqtrade.configuration import TimeRange
    from freqtrade.data import history
    from pick_threshold import _load_fold_context

    strat, cfg = _load_fold_context(cls, "NNMT", CONFIG)
    strat.ft_load_hyper_params(False)
    data = history.load_data(datadir=cfg["datadir"], pairs=pairs, timeframe=cfg["timeframe"],
                             timerange=TimeRange.parse_timerange(timerange), startup_candles=strat.startup_candle_count,
                             fail_without_data=True, data_format=cfg.get("dataformat_ohlcv", "feather"))
    return strat, strat.advise_all_indicators(data)


def _nnmt2(strat_like):
    """An NNMT2_LR_RI instance carrying the loaded strategy's runtime state (config, dp, label params)."""
    from NNMT2_LR_RI import NNMT2_LR_RI

    s = NNMT2_LR_RI.__new__(NNMT2_LR_RI)
    s.__dict__.update(strat_like.__dict__)
    return s


def grad_cut(num_features: int) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from NNMT.NNMTClassifierMLX import _NNMTHeadsLSTMModel
    from NNMT2Strategy import NNMT2Strategy

    specs = NNMT2Strategy.HEAD_SPECS
    mx.random.seed(0)
    m = _NNMTHeadsLSTMModel(num_features, max(32, 2 ** (num_features - 1).bit_length()), specs)
    m.eval()
    x = mx.array(np.random.default_rng(0).normal(size=(64, 16, num_features)).astype(np.float32))
    y = mx.array(np.eye(3, dtype=np.float32)[np.arange(64) % 3])

    def loss(mm):
        return -mx.mean(mx.sum(y * mx.log(mm(x)["signal"] + 1e-7), axis=-1))

    g = nn.value_and_grad(m, loss)(m)[1]
    norms = {}
    for k, v in tree_flatten(g):
        h = m.head_names[int(k.split(".")[1])]
        norms[h] = norms.get(h, 0.0) + float(mx.sum(v * v).item())
    return {"grad_sq_norm_from_signal_loss": norms,
            "pass": norms["signal"] > 0 and all(v == 0.0 for h, v in norms.items() if h != "signal")}


def keys() -> dict:
    from evaluation.fingerprint import load_config, load_strategy_class
    from Framework import ModelKey as MK

    cfg = load_config(STRAT / "config" / "config_wf.json")
    strict = os.environ.pop("FT_MODEL_EVAL_STRICT", None)  # NNMT2 has no weights yet: strict mode would refuse
    out = {}
    for n in ("NNMT2_LR_RI", "NNMT_LR_RI", "NNMT_LR_RI_AH", "NNMT_LR_RI_VX"):
        c = load_strategy_class(n)
        k = type(f"{n}_k", (c,), {"MODEL_TRAIN_TIMERANGE": "20210101-20230101", "MODEL_SEED": 1, "__module__": c.__module__})
        out[n] = MK.locate_for(k, cfg, k.__name__).hash
    if strict is not None:
        os.environ["FT_MODEL_EVAL_STRICT"] = strict
    return {"hashes": out, "pass": list(out.values()).count(out["NNMT2_LR_RI"]) == 1}


def main(argv=None) -> int:
    from Framework.TrainingSignals import labels_triple_barrier_sell
    import _vx_labels as V
    from NNMT2Strategy import NNMT2Strategy
    from research.indicator_screen import harvest as H

    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="f00")
    a = ap.parse_args(argv)
    plan = json.loads((STRAT / "evaluation" / "folds" / "plan_mt_lr_ri.json").read_text())
    fold = next(f for f in plan["folds"] if f["fold_id"] == a.fold)
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    strat, frames = _frames(fold["strategy_class"], fold["train_timerange"], pairs)
    s2 = _nnmt2(strat)
    tb = NNMT2Strategy.SIGNAL_TB
    res = {"fold": a.fold, "pairs": pairs, "class": fold["strategy_class"], "per_pair": {}}
    ok = True
    pooled: dict = {}
    for p, df in frames.items():
        strat.dbg_curr_df = df.copy()
        base = strat.get_training_labels(df.copy())
        s2.dbg_curr_df = df.copy()
        new = s2.get_training_labels(df.copy())
        n = len(new["trading"])
        r = {"rows": n, "trading_mismatches": int(np.sum(np.asarray(base["trading"]) != np.asarray(new["trading"])))}
        for h, spec in NNMT2Strategy.HEAD_SPECS.items():
            if h.startswith("vx"):
                y = new[h]
                r[f"{h}_classes"] = sorted(int(v) for v in np.unique(y))
                r[f"{h}_positive_rate"] = round(float(np.mean(y == 1)), 4)
        frame = df.iloc[len(df) - n:].reset_index(drop=True)
        dates = pd.to_datetime(frame["date"], utc=True)
        c = H.read_cache(p, ["high", "low", "close", "volume", "label:tb_buy"])
        c["date"] = pd.to_datetime(c["date"], utc=True)
        c = c.set_index("date")
        keep = np.arange(n) < n - int(tb["horizon"])
        shared = keep & dates.isin(c.index).to_numpy()
        sig = np.asarray(new["signal"])
        cache_buy = c["label:tb_buy"].reindex(dates).to_numpy()
        ind_sell = labels_triple_barrier_sell(pd.DataFrame({"close": c["close"].to_numpy()}), horizon=int(tb["horizon"]),
                                              pt=tb["sell_pt"], sl=tb["sell_sl"]).to_numpy() > 0.5
        ind_sell = pd.Series(ind_sell, index=c.index).reindex(dates).to_numpy()
        m = shared & np.isfinite(cache_buy)
        # final classes from independent sources: sell (recomputed) wins, else the cache's buy, else hold
        exp = np.where(ind_sell[m].astype(bool), 0, np.where(cache_buy[m] > 0.5, 2, 1))
        # vx labels against the vx study's own labels (the same function on the cache's candles), shared bars with a
        # full horizon in the frame
        for h, spec in NNMT2Strategy.HEAD_SPECS.items():
            if h.startswith("vx"):
                hz = int(spec["horizon"])
                ref = pd.Series(V.vx_label(c["high"], c["low"], c["close"], hz, float(spec["k"])), index=c.index).reindex(dates).to_numpy()
                mm = (np.arange(n) < n - hz) & np.isfinite(ref)
                r[f"{h}_compared"] = int(mm.sum())
                r[f"{h}_mismatches"] = int(np.sum(np.asarray(new[h])[mm] != ref[mm]))
                r[f"{h}_cache_positive_rate_same_bars"] = round(float(np.mean(ref[mm] == 1)), 4)
        r["frame_zero_volume_share"] = round(float(np.mean(frame["volume"].to_numpy(float) <= 0)), 4)
        r["signal_compared"] = int(m.sum())
        r["signal_mismatches"] = int(np.sum(sig[m] != exp))
        r["signal_shares"] = {k: round(float(np.mean(sig == v)), 4) for k, v in (("sell", 0), ("hold", 1), ("buy", 2))}
        r["pass"] = bool(r["trading_mismatches"] == 0 and r["signal_mismatches"] == 0
                         and all(r[f"{h}_mismatches"] == 0 for h in NNMT2Strategy.HEAD_SPECS if h.startswith("vx"))
                         and all(r[f"{h}_classes"] == [0, 1] for h in NNMT2Strategy.HEAD_SPECS if h.startswith("vx")))
        for h in NNMT2Strategy.HEAD_SPECS:
            if h.startswith("vx"):
                pooled.setdefault(h, []).append(np.asarray(new[h])[frame["volume"].to_numpy(float) > 0])
        ok &= r["pass"]
        res["per_pair"][p] = r
        print(p, json.dumps(r), flush=True)
    # k_H was set for a 40% positive rate pooled over the 10 pairs on volume > 0 bars: the band is judged on that
    # population (amendment 2026-11-01, before any NNMT2 training: the training frame also holds gap-filled
    # zero-volume candles, up to 65% of a pair, whose tiny ATR makes the next real candle a 'move')
    res["vx_positive_rate_pooled"] = {h: round(float(np.mean(np.concatenate(v) == 1)), 4) for h, v in pooled.items()}
    ok &= all(0.35 <= v <= 0.45 for v in res["vx_positive_rate_pooled"].values())
    res["gradient"] = grad_cut(32)  # NNMT_LR_RI's input width: 24 indicators + raw8
    res["keys"] = keys()
    res["pass"] = bool(ok and res["gradient"]["pass"] and res["keys"]["pass"])
    (HERE / f"instrument_{a.fold}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"pass": res["pass"], "vx_pooled": res["vx_positive_rate_pooled"], "gradient": res["gradient"]["pass"],
                      "keys": res["keys"]}, default=str))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
