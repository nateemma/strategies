"""058 stacking check (light, CPU): does a tree for the ATR triple barrier gain from out-of-fold predictions of other
forward labels and of forward volatility, over the same tree on the inputs alone?

Pre-registered in research/flh/stack_check.json (committed before the first run). Arms, all
HistGradientBoostingClassifier(max_iter=200, max_depth=3, lr=0.05) as the 057 tree baseline, aro24 current-bar inputs:
  a      inputs only
  b_all  inputs + OOF aux label probabilities (p_buy, p_sell per aux label) + OOF forward-vol forecast
  b_lab  inputs + OOF aux label probabilities only
  b_vol  inputs + OOF forward-vol forecast only
Aux labels = the candidates in stack_check.json whose label audit (diagnosis/label_audit.json) shows past_reach 0
(read only future bars). Forward vol target = log(std r[t+1..t+H] / std r[t-H+1..t]), r = 1-bar log close returns.
OOF: within each fold's training span, 4 chronological blocks; an aux model trained on the other blocks (rows within
H bars of the held block dropped) predicts the held block; test rows get aux models trained on the whole span.
Training rows: t + H < test start (purge); every `stride`-th bar. Test rows: the fold's test span, volume > 0.
Score: p_buy vs the realised forward return log(close[t+H]/open[t+1]) (AUC), vs TB BUY (own AUC), top-decile net
(cost_bp), per era, day-block bootstrap; paired differences b - a on the same draws.
Writes research/flh/diagnosis/stack_check.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
H = 48
STEP = pd.Timedelta(minutes=15)


def _hgb(kind="clf"):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    kw = dict(max_iter=200, max_depth=3, learning_rate=0.05, random_state=1)
    return HistGradientBoostingClassifier(**kw) if kind == "clf" else HistGradientBoostingRegressor(**kw)


def _pair_table(pair: str, aux: list[str]) -> pd.DataFrame:
    from research.flh.inputs import load_inputs, load_labels

    X, cols = load_inputs("aro24", pair)
    X["date"] = pd.to_datetime(X["date"], utc=True)
    o, c = X["open"].to_numpy(float), X["close"].to_numpy(float)
    n = len(X)
    fwd = np.full(n, np.nan)
    fwd[: n - H] = np.log(c[H:] / o[1: n - H + 1])
    r = np.diff(np.log(c), prepend=np.nan)
    rs = pd.Series(r)
    past_sd = rs.rolling(H).std().to_numpy()
    fut_sd = rs[::-1].rolling(H).std()[::-1].shift(-1).to_numpy()          # std of r[t+1..t+H]
    with np.errstate(divide="ignore", invalid="ignore"):
        vol = np.log(fut_sd / past_sd)
    out = X[["date", "volume"] + cols].copy()
    out["pair"], out["fwd_ret"], out["y_vol"] = pair, fwd, vol
    for lab in ["triple_barrier_atr"] + aux:
        L = load_labels(lab, pair)
        L["date"] = pd.to_datetime(L["date"], utc=True)
        out = out.merge(L[["date", "y"]].rename(columns={"y": f"y__{lab}"}), on="date", how="left")
    return out, cols


def _aux_feats(train: pd.DataFrame, pred: pd.DataFrame, cols: list[str], aux: list[str]) -> pd.DataFrame:
    """aux model outputs for `pred` rows, each aux model fitted on `train` rows."""
    f = pd.DataFrame(index=pred.index)
    for lab in aux:
        t = train[train[f"y__{lab}"] >= 0]
        m = _hgb().fit(t[cols], t[f"y__{lab}"].astype(int))
        p = m.predict_proba(pred[cols])
        cl = list(m.classes_)
        f[f"aux_buy__{lab}"] = p[:, cl.index(2)] if 2 in cl else 0.0
        f[f"aux_sell__{lab}"] = p[:, cl.index(0)] if 0 in cl else 0.0
    t = train[np.isfinite(train["y_vol"])]
    f["aux_vol"] = _hgb("reg").fit(t[cols], t["y_vol"]).predict(pred[cols])
    return f


def _oof(train: pd.DataFrame, cols: list[str], aux: list[str], k: int = 4) -> pd.DataFrame:
    d = train["date"]
    edges = d.quantile(np.linspace(0, 1, k + 1)).to_numpy()
    parts = []
    for i in range(k):
        lo, hi = edges[i], edges[i + 1]
        held = (d >= lo) & ((d < hi) if i < k - 1 else (d <= hi))
        gap = (d >= lo - H * STEP) & (d <= hi + H * STEP)
        parts.append(_aux_feats(train[~gap], train[held], cols, aux))
    return pd.concat(parts).loc[train.index]


def run(stride: int = 4) -> dict:
    from research.flh.cells import fold_plan
    from research.model_check.core.stats import Days, decile_table, score_ci

    pre = json.loads((HERE / "stack_check.json").read_text())
    audit = json.loads((HERE / "diagnosis" / "label_audit.json").read_text())["rows"]
    aux = [a for a in pre["aux_candidates"] if audit.get(a, {}).get("past_reach", 1) == 0]
    dropped = [a for a in pre["aux_candidates"] if a not in aux]
    print("aux labels:", aux, "| dropped by the audit:", dropped, flush=True)
    eras = json.loads((HERE / "preregistration.json").read_text())["default_eras"]
    cost = json.loads((HERE / "preregistration.json").read_text())["cost_bp"]
    from research.flh.inputs import Provider

    pairs = Provider("NNNC_A_Raw_Open").pairs()
    tabs = [_pair_table(p, aux) for p in pairs]
    cols = tabs[0][1]
    D = pd.concat([t for t, _ in tabs], ignore_index=True)
    preds = []
    for f in fold_plan(pre["folds"]):
        ts, te = pd.Timestamp(f["test_start"], tz="UTC"), pd.Timestamp(f["test_end"], tz="UTC") + pd.Timedelta(days=1)
        tr0 = pd.Timestamp(f["train_start"], tz="UTC")
        tr = D[(D.date >= tr0) & (D.date + H * STEP < ts) & (D["y__triple_barrier_atr"] >= 0) & (D.volume > 0)]
        tr = tr.groupby("pair", group_keys=False).apply(lambda g: g.iloc[::stride])
        te_ = D[(D.date >= ts) & (D.date < te) & (D["y__triple_barrier_atr"] >= 0) & (D.volume > 0)
                & np.isfinite(D.fwd_ret)]
        A_tr, A_te = _oof(tr, cols, aux), _aux_feats(tr, te_, cols, aux)
        lab_c = [c for c in A_tr.columns if c.startswith("aux_buy") or c.startswith("aux_sell")]
        arms = {"a": [], "b_all": lab_c + ["aux_vol"], "b_lab": lab_c, "b_vol": ["aux_vol"]}
        out = te_[["date", "pair", "fwd_ret", "y__triple_barrier_atr"]].copy()
        out["fold"], out["era"] = f["fold_id"], eras[f["fold_id"]]
        y = tr["y__triple_barrier_atr"].astype(int)
        for arm, extra in arms.items():
            Xtr = pd.concat([tr[cols], A_tr[extra]], axis=1)
            Xte = pd.concat([te_[cols], A_te[extra]], axis=1)
            m = _hgb().fit(Xtr, y)
            out[f"p__{arm}"] = m.predict_proba(Xte)[:, list(m.classes_).index(2)]
        preds.append(out)
        print(f"{f['fold_id']}: train {len(tr)} test {len(te_)} done", flush=True)
    P = pd.concat(preds, ignore_index=True)
    d_out = HERE / "diagnosis"
    P.to_parquet(d_out / "stack_check_pred.parquet", index=False)
    res = {"aux_used": aux, "aux_dropped_by_audit": dropped, "stride": stride, "eras": {}}
    for era in ("early", "late"):
        g = P[P.era == era]
        days = Days.of(g["date"])
        own = (g["y__triple_barrier_atr"] == 2).astype(float).to_numpy()
        r = {}
        for arm in ("a", "b_all", "b_lab", "b_vol"):
            s = g[f"p__{arm}"].to_numpy(float)
            r[arm] = {"ret_auc": score_ci(days, s, g.fwd_ret.to_numpy(float), "auc"),
                      "own_auc": score_ci(days, s, own, "auc"),
                      "top_decile_net_bp": decile_table(days, s, 1e4 * g.fwd_ret.to_numpy(float),
                                                        g["fold"].to_numpy(), cost)["top_decile_net_bp"]}
            if arm != "a":
                a = g["p__a"].to_numpy(float)
                r[arm]["ret_auc_minus_a"] = score_ci(days, s, g.fwd_ret.to_numpy(float), "auc", against=(a, 0.0))
                r[arm]["own_auc_minus_a"] = score_ci(days, s, own, "auc", against=(a, 0.0))
        res["eras"][era] = r
    v = {}
    for arm in ("b_all", "b_lab", "b_vol"):
        dif = [res["eras"][e][arm]["ret_auc_minus_a"] for e in ("early", "late")]
        if all(x["value"] > 0 and x["ci"][0] > 0 for x in dif):
            v[arm] = "ADDS"
        elif all(x["value"] > 0 for x in dif):
            v[arm] = "SUGGESTIVE"
        else:
            v[arm] = "NO"
    res["verdict"] = v
    (d_out / "stack_check.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    fm = lambda x: f"{x['value']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"
    md = ["# Stacking check: ATR triple barrier tree, aro24 inputs", "",
          f"aux labels used: {aux}; dropped by the audit: {dropped}; stride {stride}", "",
          "| arm | era | return AUC | minus a | own AUC | minus a | top decile net bp |", "|---|---|---|---|---|---|---|"]
    for arm in ("a", "b_all", "b_lab", "b_vol"):
        for e in ("early", "late"):
            x = res["eras"][e][arm]
            md.append(f"| {arm} | {e} | {fm(x['ret_auc'])} | {fm(x['ret_auc_minus_a']) if arm != 'a' else '-'} | "
                      f"{fm(x['own_auc'])} | {fm(x['own_auc_minus_a']) if arm != 'a' else '-'} | "
                      f"{x['top_decile_net_bp']['value']:+.1f} |")
    md += ["", "Verdict (pre-registered): " + ", ".join(f"{k} {w}" for k, w in v.items())]
    (d_out / "stack_check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return res


if __name__ == "__main__":
    run()
