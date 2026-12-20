"""088 option 1 (f16 amendment 8): the candle-only post-or-take rule, frozen for the f16 blind fold.

The model is 088's pre-registered candle-only placebo form (standardised logistic regression, C = 1, on c_ret_1,
c_range_1, c_ret_5, dist_bp, is_tp, is_time predicting P(post does not fill as maker)); take iff
P x mean(saving | not maker) + (1 - P) x mean(saving | maker) > 0. Fitted ONCE on every seed-1 MX decision before f16
(2022, f00-f14, f15) and written to models/candle_frozen.json; nothing is tuned.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.exit_pot.candle fit|build|smoke|agree
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from research.exit_pot import pot as P
from research.kraken_mx import mx

MODEL = P.HERE / "models" / "candle_frozen.json"
SIDECAR = P.HERE / "sidecar"
CLS = f"{mx.CLS['wf']}C"                      # NNNC_CS_ARO_KN_G03_CHE2S25MXC
SMOKE = "kn_mxcsmoke"


def fit() -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    d = P._dec().merge(pd.read_csv(P.OUT / "features.csv"), on="id")
    d = d[d.seed == 1]
    y = (d.outcome != "maker").astype(int).to_numpy()
    X = d[P.CANDLE].to_numpy()
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X), y)
    m = {"features": P.CANDLE, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(),
         "intercept": float(lr.intercept_[0]), "mean_saving_bp_not_maker": float(d.saving_bp[y == 1].mean()),
         "mean_saving_bp_maker": float(d.saving_bp[y == 0].mean()), "train_n": int(len(d)), "train_not_maker": int(y.sum()),
         "train_eras": sorted(d.era.unique().tolist()), "train_last_decision": d.time.max().isoformat(),
         "note": "088 candle-only form, fitted once on all seed-1 MX decisions before f16 (amendment 8); in-sample savings "
                 "deliberately not computed"}
    MODEL.parent.mkdir(exist_ok=True)
    MODEL.write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps({k: m[k] for k in ("coef", "intercept", "train_n", "train_not_maker", "train_last_decision")}))
    print("sha256", hashlib.sha256(MODEL.read_bytes()).hexdigest())
    return 0


def take(m: dict, x: list) -> tuple[bool, float, float]:
    z = m["intercept"] + sum(c * (v - mu) / s for c, v, mu, s in zip(m["coef"], x, m["mean"], m["scale"]))
    p = 1 / (1 + np.exp(-z))
    e = p * m["mean_saving_bp_not_maker"] + (1 - p) * m["mean_saving_bp_maker"]
    return bool(e > 0), float(p), float(e)


def build() -> int:
    """the walk-forward class (for the mechanics smoke only) and a one-fold smoke plan"""
    parent = mx.CLS["wf"]
    (mx.NNNC / f"{CLS}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{CLS}: 088 candle-only post-or-take on {parent} (research/exit_pot/candle.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from _pot_exit import CandlePotMixin  # noqa: E402\nfrom {parent} import {parent}  # noqa: E402\n\n\n"
        f"class {CLS}(CandlePotMixin, {parent}):\n    POT_ON = True\n"
        f"    MODEL_KEY_IGNORED = CandlePotMixin.MODEL_KEY_IGNORED + {parent}.MODEL_KEY_IGNORED\n"
        f"    MODEL_KEY_METHODS_IGNORED = CandlePotMixin.MODEL_KEY_METHODS_IGNORED + {parent}.MODEL_KEY_METHODS_IGNORED\n")
    j = json.loads((mx.NNNC / f"{parent}.json").read_text())
    j["strategy_name"] = CLS
    (mx.NNNC / f"{CLS}.json").write_text(json.dumps(j, indent=4) + "\n")
    q = copy.deepcopy(mx.GC._plan(mx.RID["wf"](1)))
    q.update(run_id=SMOKE, base_strategy=CLS, derived_from=mx.RID["wf"](1),
             note="088 amendment-8 smoke: candle-only post-or-take mechanics on f14, seed 1 (P&L not read)")
    q["folds"] = [dict(f, strategy_class=f"{CLS}_{f['fold_id']}", arm_tag=f"{SMOKE}_{f['fold_id']}", status="planned")
                  for f in q["folds"] if f["fold_id"] == "f14"]
    mx.GC._write(SMOKE, q)
    print("built", CLS, SMOKE)
    return 0


def agree() -> int:
    """mechanics: every logged decision re-scored offline from the archive 1-minute bars must agree; take share 1-99 %"""
    m = json.loads(MODEL.read_text())
    f = SIDECAR / f"{CLS}_f14.jsonl"
    ev = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    bars, bad, n_take = {}, [], 0
    for e in ev:
        sym = e["pair"].split("/")[0]
        if sym not in bars:
            bars[sym] = P._bars(sym, "wf")
        t = pd.Timestamp(e["time"])
        c = P._candle(bars[sym], t)
        x = [c["c_ret_1"], c["c_range_1"], c["c_ret_5"], e["feats"][3], e["feats"][4], e["feats"][5]]
        tk, p, _ = take(m, x)
        n_take += int(e["take"])
        if tk != e["take"] or abs(p - e["p"]) > 1e-9:
            bad.append({"time": e["time"], "pair": e["pair"], "log": e["take"], "offline": tk, "p_log": e["p"], "p_off": p})
    t = pd.DataFrame(mx.M1.trades("MXCsmoke")) if "MXCsmoke" in mx.mk.BOOKS else None
    r = {"decisions_logged": len(ev), "disagree": len(bad), "take_share_logged": round(n_take / max(1, len(ev)), 3),
         "examples": bad[:5], "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
         "trades": None if t is None else int(len(t[t.fold_id == "f14"]))}
    r["pass"] = bool(ev and not bad and 0.01 <= r["take_share_logged"] <= 0.99)
    (P.OUT / "candle_smoke.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r))
    return 0 if r["pass"] else 1


mx.mk.BOOKS["MXCsmoke"] = (SMOKE, 1)

if __name__ == "__main__":
    raise SystemExit({"fit": fit, "build": build, "agree": agree}[sys.argv[1]]())
