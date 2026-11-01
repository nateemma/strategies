"""Vol-expansion heads, stage 0 (preregistration.json): k_H calibration on f00's training window, then the
ORACLE check -- does the realised vx_H at the 412 early width-book trades' signal bars separate their
outcomes? -- and, descriptive, how much of vx_H a trailing 'it moved last H bars' score already recovers.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.vx_heads.stage0
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]

HERE = Path(__file__).resolve().parent
SIG = STRAT / "research" / "nnnc_framework" / "signals"


def pair_frames(pairs: list[str]) -> dict[str, pd.DataFrame]:
    from research.indicator_screen import harvest as H

    out = {}
    for p in pairs:
        c = H.read_cache(p, ["high", "low", "close", "volume"])
        c["date"] = pd.to_datetime(c["date"], utc=True)
        out[p] = c.reset_index(drop=True)
    return out


def calibrate(frames: dict, horizons: list[int]) -> dict[int, float]:
    import _vx_labels as V

    lo, hi = pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2023-01-01", tz="UTC")
    k = {}
    for h in horizons:
        r = []
        for c in frames.values():
            x = V.future_ratio(c["high"], c["low"], c["close"], h)
            m = (c["date"] >= lo) & (c["date"] < hi) & (c["volume"] > 0) & np.isfinite(x)
            r.append(x[m.to_numpy()])
        k[h] = round(float(np.quantile(np.concatenate(r), 0.60)), 4)
    return k


def main(argv=None) -> int:
    import _vx_labels as V
    from research.indicator_screen import harvest as H
    from research.new_inputs import trades as TR
    from research.new_inputs.screen import partial_spearman
    from research.nnmt import judge as J
    from sklearn.metrics import roc_auc_score

    path = HERE / "preregistration.json"
    pr = json.loads(path.read_text())
    bad = J._refused(path, {**pr, "folds": [], "arms": {}})
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    hs = pr["label_definition"]["horizons"]
    frames = pair_frames(sorted(H.base_config()["exchange"]["pair_whitelist"]))
    out = {"k": calibrate(frames, hs)}
    (HERE / "stage0.json").write_text(json.dumps(out, indent=1))   # k recorded before any score
    print("k:", out["k"], flush=True)

    t = TR.trades()
    chk = t.attrs.get("check") or {}
    if len(t) != TR.EXPECTED_TRADES or abs(chk.get("control_at_share_gap", 0) - TR.EXPECTED_GAP) >= 1e-3:
        print("REFUSED: instrument did not reproduce", chk)
        return 2
    folds = sorted(t["fold"].unique())
    sig = pd.concat([pd.read_parquet(SIG / f"ARO_{f}.parquet", columns=["date", "pair", "atr_pct_roll"]).assign(fold=f)
                     for f in folds], ignore_index=True)
    sig["date"] = pd.to_datetime(sig["date"], utc=True)
    tt = t.assign(signal_date=pd.to_datetime(t["signal_date"], utc=True)).merge(
        sig.rename(columns={"date": "signal_date"}), on=["fold", "pair", "signal_date"], how="left")
    rule = pr["stage0"]
    res = {}
    for h in hs:
        k = out["k"][h]
        cols = []
        for p, c in frames.items():
            cols.append(pd.DataFrame({"pair": p, "signal_date": c["date"],
                                      "ratio": V.future_ratio(c["high"], c["low"], c["close"], h),
                                      "past": V.past_ratio(c["high"], c["low"], c["close"], h)}))
        lab = pd.concat(cols, ignore_index=True)
        x = tt.merge(lab, on=["pair", "signal_date"], how="left")
        x = x[np.isfinite(x["ratio"]) & np.isfinite(x["atr_pct_roll"])]
        vx = x["ratio"] >= k
        gap = float(x.loc[vx, "pp"].mean() - x.loc[~vx, "pp"].mean())
        ctrl = lambda g: [g["bb_width"], g["atr_pct_roll"]]  # noqa: E731
        pv = partial_spearman(x["ratio"], x["pp"], ctrl(x))
        per = {f: partial_spearman(g["ratio"], g["pp"], ctrl(g)) for f, g in x.groupby("fold")}
        sign = np.sign(gap)
        nfold = int(sum(1 for v in per.values() if v is not None and np.sign(v) == sign and sign != 0))
        ok = abs(gap) >= 0.05 and np.sign(pv or 0) == sign and nfold >= 5
        # descriptive persistence AUC on early test-window bars
        ys, ss = [], []
        for f in folds:
            g = sig[sig["fold"] == f][["pair", "date"]].rename(columns={"date": "signal_date"}).merge(
                lab, on=["pair", "signal_date"], how="left")
            g = g[np.isfinite(g["ratio"]) & np.isfinite(g["past"])]
            ys.append((g["ratio"] >= k).to_numpy())
            ss.append(g["past"].to_numpy())
        y, s = np.concatenate(ys), np.concatenate(ss)
        res[h] = {"k": k, "trades": int(len(x)), "vx_share_on_trades": round(float(vx.mean()), 4),
                  "oracle_gap": round(gap, 4), "pp_move": round(float(x.loc[vx, "pp"].mean()), 4),
                  "pp_nomove": round(float(x.loc[~vx, "pp"].mean()), 4),
                  "oracle_partial_vol": pv, "per_fold": per, "sign_folds": nfold,
                  "direction": "+" if sign > 0 else "-", "pass": bool(ok),
                  "test_positive_rate": round(float(y.mean()), 4),
                  "persistence_auc": round(float(roc_auc_score(y, s)), 4)}
    out["horizons"] = res
    out["gate_stage1"] = any(r["pass"] for r in res.values())
    (HERE / "stage0.json").write_text(json.dumps(out, indent=1, default=str))
    show = {h: {k2: r[k2] for k2 in ("k", "vx_share_on_trades", "oracle_gap", "pp_move", "pp_nomove",
                                      "oracle_partial_vol", "sign_folds", "persistence_auc", "pass")} for h, r in res.items()}
    print(json.dumps({"horizons": show, "gate_stage1": out["gate_stage1"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
