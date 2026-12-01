"""074 head fusion, step 1: per (model, fold), the NNMT2 heads' summaries z_h (LSTM last step -> LayerNorm) and
target-class probabilities on the validation-tail fit rows and the card's test rows (preregistration.json).

Never trains: the fold classes load through fold_table (strict model keys). MLX on the CPU. Each loaded strategy
instance's get_predictions is wrapped: after the strategy's own prediction, the same input tensor is run through
the model's own layers (lstms / lns / heads, eval mode) to read z_h; that replay must reproduce the model's
probabilities (instrument). Output: user_data/data/head_fusion/<model>_<fold>.parquet (not committed) and
research/head_fusion/capture/<model>_<fold>.json (instrument record, committed).

    cd user_data/strategies && OMP_NUM_THREADS=4 PYTHONPATH=.:evaluation ../../.venv/bin/python research/head_fusion/capture.py --model mt2drs --fold f02
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
DATA = STRAT.parents[1] / "user_data" / "data" / "head_fusion"
H = 48
STRIDE = 4
TOL = 1e-5
MODELS = {
    "mt2drs": {"prefix": "MT2DRS", "card": "nnmt2__NNMT2_LR_RI_TBA_BT_DIR_RS__057_mt2drs", "fold_key": "057_mt2drs"},
    "mt2d": {"prefix": "MT2D", "card": "nnmt2__NNMT2_LR_RI_TBA_BT_DIR__041_mt2d", "fold_key": "041_mt2d"},
}
CAP: list[dict] = []


def _ns(s) -> pd.Series:
    """UTC datetimes at ns resolution (freqtrade's frames are ms; joins and the stride clock need one unit)."""
    return pd.Series(pd.to_datetime(pd.Series(s).to_numpy(), utc=True)).astype("datetime64[ns, UTC]").reset_index(drop=True)


def replay(model, x):
    """_NNMTHeadsLSTMModel.__call__ in eval mode (dropout = identity), returning the summaries too."""
    import mlx.core as mx

    out, z = {}, {}
    order = sorted(range(len(model.head_names)), key=lambda i: bool(model.head_inputs[model.head_names[i]]))
    for i in order:
        h = model.head_names[i]
        d = model.drop_tail[h]
        seq, _ = model.lstms[i](x if d == 0 else x[:, :, : model.num_features - d])
        z[h] = model.lns[i](seq[:, -1, :])
        zi = z[h]
        ins = model.head_inputs[h]
        if ins:
            zi = mx.concatenate([zi, mx.stack([out[j][:, 1] for j in ins], axis=-1)], axis=-1)
        out[h] = model.heads[i](zi)
    return z, out


def _wrap(strat) -> None:
    import mlx.core as mx

    orig = strat.get_predictions

    def get_predictions(dataframe, classifier):
        res = orig(dataframe, classifier)
        df_norm = strat.scale_dataframe(dataframe)
        tensor = strat.dataframeUtils.df_to_tensor(df_norm, strat.seq_len, method=0)
        model = classifier.model
        model.eval()
        x = mx.array(np.asarray(tensor), dtype=mx.float32)
        n_chunk, zs, ps = 20000, [], []
        for a in range(0, x.shape[0], n_chunk):
            z, out = replay(model, x[a: a + n_chunk])
            mx.eval(*z.values(), *out.values())
            zs.append({h: np.asarray(v) for h, v in z.items()})
            ps.append({h: np.asarray(v) for h, v in out.items()})
        heads = list(strat.HEAD_SPECS)
        z = {h: np.concatenate([c[h] for c in zs]) for h in heads}
        p = {h: np.concatenate([c[h] for c in ps]) for h in heads}
        own = strat._head_probs
        rep_diff = max(float(np.max(np.abs(np.nan_to_num(p[h]) - own[h]))) for h in heads)
        m = len(z[heads[0]])
        tgt = {h: int(strat.HEAD_SPECS[h]["target"]) for h in heads}
        CAP.append({"pair": strat.curr_pair, "dates": _ns(dataframe["date"].iloc[len(dataframe) - m:]),
                    "z": z, "p": {h: p[h][:, tgt[h]] for h in heads}, "x": np.asarray(tensor)[:, -1, :],
                    "replay_max_diff": rep_diff})
        return res

    strat.get_predictions = get_predictions


def _install() -> None:
    import pick_threshold as PT
    from research.head_sizer import signals as HSS

    HSS._no_transition()
    if getattr(PT._load_fold_context, "_head_fusion", False):
        return
    orig = PT._load_fold_context

    def wrapped(*a, **k):
        strat, cfg = orig(*a, **k)
        _wrap(strat)
        return strat, cfg

    wrapped._head_fusion = True
    PT._load_fold_context = wrapped


def _pass(cls: str, a: pd.Timestamp, b: pd.Timestamp) -> dict:
    """one fold_table pass; the last capture per pair (populate may run more than once)."""
    from research.nnnc_framework.signals import fold_table

    CAP.clear()
    t = fold_table(cls, f"{a:%Y%m%d}-{b:%Y%m%d}", "NNMT")
    caps = {c["pair"]: c for c in CAP}
    return t, caps


def _frame(c: dict, heads: list[str]) -> pd.DataFrame:
    cols = {"date": c["dates"], "pair": c["pair"]}
    for h in heads:
        cols[f"p__{h}"] = c["p"][h].astype(np.float32)
    df = pd.DataFrame(cols)
    zc = np.concatenate([c["z"][h] for h in heads], axis=1).astype(np.float32)
    nf = c["z"][heads[0]].shape[1]
    zdf = pd.DataFrame(zc, columns=[f"z__{h}__{k}" for h in heads for k in range(nf)])
    xdf = pd.DataFrame(c["x"].astype(np.float32), columns=[f"x__{k}" for k in range(c["x"].shape[1])])
    return pd.concat([df, zdf, xdf], axis=1)


def _fwd(pairs: list[str], datadir: Path) -> pd.DataFrame:
    from freqtrade.data.history import load_pair_history

    out = []
    for p in pairs:
        d = load_pair_history(p, "15m", datadir, fill_up_missing=True, data_format="feather")
        o, c = d["open"].to_numpy(float), d["close"].to_numpy(float)
        f = np.full(len(d), np.nan)
        f[: len(d) - H] = np.log(c[H:] / o[1: len(d) - H + 1])
        out.append(pd.DataFrame({"date": _ns(d["date"]), "pair": p, "fwd_ret_calc": f,
                                 "volume": d["volume"].to_numpy(float)}))
    return pd.concat(out, ignore_index=True)


def run(model: str, fid: str) -> dict:
    import mlx.core as mx
    from research.head_sizer import signals as HSS
    from research.indicator_screen import harvest as H_

    mx.set_default_device(mx.cpu)
    spec = MODELS[model]
    _install()
    cfg = H_.base_config()
    pairs = sorted(cfg["exchange"]["pair_whitelist"])
    fold, ts = HSS.tails(fid, pairs)
    cls = f"{spec['prefix']}_{fid}"
    rec = {"model": model, "fold": fid, "class": cls, "test_start": str(fold.start), "test_end": str(fold.end),
           "tail_starts": {p: str(v) for p, v in ts.items()}}

    # fit rows: the tail pass (training window start .. test start), as head_sizer.signals.two_pass
    _, cap_t = _pass(cls, fold.train_start, fold.start)
    heads = None
    fit = []
    for p, c in cap_t.items():
        heads = heads or list(c["z"])
        f = _frame(c, heads)
        fit.append(f[(f["date"] >= pd.Timestamp(ts[p])) & (f["date"] < fold.start)])
    fit = pd.concat(fit, ignore_index=True)
    purge_end = fold.start - pd.Timedelta(minutes=15 * H)
    fit = fit[fit["date"] < purge_end]
    clock = (fit["date"].astype("int64") // (15 * 60 * 10**9)) % STRIDE
    fit = fit[clock.to_numpy() == 0]
    rec["replay_max_diff_tail"] = max(c["replay_max_diff"] for c in cap_t.values())

    # test rows: the test-window pass, on the card table's rows
    _, cap_s = _pass(cls, fold.start, fold.end)
    rec["replay_max_diff_test"] = max(c["replay_max_diff"] for c in cap_s.values())
    test = pd.concat([_frame(c, heads) for c in cap_s.values()], ignore_index=True)
    card = STRAT / "research" / "model_check" / "runs" / spec["card"]
    ct = pd.read_parquet(card / "table.parquet", columns=["date", "pair", "fold_key", "era", "fwd_ret",
                                                           *[f"pred__{h}" for h in heads]])
    ct = ct[ct["fold_key"] == f"{spec['fold_key']}/{fid}"].reset_index(drop=True)  # _ns returns a 0..n index
    ct["date"] = _ns(ct["date"])
    test = ct.merge(test, on=["date", "pair"], how="left")
    rec["test_rows"] = int(len(test))
    rec["test_rows_missing_capture"] = int(test[f"p__{heads[0]}"].isna().sum())
    rec["card_pred_max_diff"] = max(float(np.nanmax(np.abs(test[f"p__{h}"] - test[f"pred__{h}"]))) for h in heads)

    fr = _fwd(pairs, Path(cfg["datadir"]))
    test = test.merge(fr[["date", "pair", "fwd_ret_calc"]], on=["date", "pair"], how="left")
    rec["fwd_ret_max_diff"] = float(np.nanmax(np.abs(test["fwd_ret"] - test["fwd_ret_calc"])))
    rec["fwd_ret_missing"] = int(test["fwd_ret_calc"].isna().sum())
    fit = fit.merge(fr, on=["date", "pair"], how="left")
    fit = fit[(fit["volume"] > 0) & np.isfinite(fit["fwd_ret_calc"])]
    fit = fit.rename(columns={"fwd_ret_calc": "fwd_ret"}).drop(columns=["volume"])
    fit["era"], fit["part"] = "fit", "fit"
    rec["purge_violations"] = int((fit["date"] + pd.Timedelta(minutes=15 * H) >= fold.start).sum())
    rec["fit_rows"] = int(len(fit))
    rec["fit_rows_per_pair"] = fit.groupby("pair").size().to_dict()
    test = test.drop(columns=["fwd_ret_calc", *[f"pred__{h}" for h in heads], "fold_key"])
    test["part"] = "test"
    rec["heads"] = heads
    rec["nf"] = int(sum(c.startswith(f"z__{heads[0]}__") for c in test.columns))
    rec["pass"] = bool(rec["replay_max_diff_tail"] <= TOL and rec["replay_max_diff_test"] <= TOL
                       and rec["test_rows_missing_capture"] == 0 and rec["card_pred_max_diff"] <= TOL
                       and rec["fwd_ret_max_diff"] <= 1e-9 and rec["fwd_ret_missing"] == 0
                       and rec["purge_violations"] == 0 and rec["fit_rows"] > 0)
    DATA.mkdir(parents=True, exist_ok=True)
    pd.concat([fit, test], ignore_index=True).to_parquet(DATA / f"{model}_{fid}.parquet")
    (HERE / "capture").mkdir(exist_ok=True)
    (HERE / "capture" / f"{model}_{fid}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--fold", required=True)
    a = ap.parse_args()
    rec = run(a.model, a.fold)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("tail_starts", "fit_rows_per_pair")}, default=str))
    return 0 if rec["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
