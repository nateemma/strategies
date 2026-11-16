"""056 diagnostic (user option 1, after the FAIL verdict): did the retrained networks learn their targets?

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.zlema_target.diag [tables|score]

tables: each arm's predict_gain on every fold's TEST window (research.nnnc_framework.signals.fold_table: one forward
        pass through the trained weights, strict model-key mode, never trains) -> preds/<rid>_<fid>.parquet
score:  on the NNPredict book's gbb candidate bars (055's sinks, the same bars 055's logistic was scored on), per arm x
        target cell (zl12_h16, zl24_h16, raw_h16) x era:
          BA_sign   balanced accuracy of pred > 0 for the cell's bit
          BA_z      the same for pred above its own rolling 200-bar per-pair mean (the gate's z direction)
          rho       Spearman(pred, r)
          fired     share bit=1 among the bars the model's gate fired (enter_long), minus the base rate
        early scored on f01-f07 (055's logistic had no f00 training data), late f08-f14. The 055 logistic and
        persistence BAs are printed alongside. Descriptive; nothing is registered or adopted.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.zlema_oracle import zo
from research.zlema_target.build import ARMS, FOLDS, HERE

PREDS = HERE / "preds"
SINK = zo.ROOT / "user_data" / "data" / "leak_oracle"
CELLS = ("zl12_h16", "zl24_h16", "raw_h16")
OUT = HERE / "diag.json"


def tables() -> int:
    from research.nnnc_framework.signals import fold_table

    PREDS.mkdir(exist_ok=True)
    for rid in ARMS:
        for f in json.loads((FOLDS / f"plan_{rid}.json").read_text())["folds"]:
            dest = PREDS / f"{rid}_{f['fold_id']}.parquet"
            if dest.exists():
                continue
            t = fold_table(f["strategy_class"], f["test_timerange"], "NNPredict")
            t[["date", "pair", "predict_gain", "enter_long"]].to_parquet(dest)
            print(rid, f["fold_id"], len(t), int(t["enter_long"].sum()), flush=True)
    return 0


def sinks(tag: str) -> pd.DataFrame:
    wins = {f["fold_id"]: (pd.Timestamp(f["test_start"], tz="UTC"), pd.Timestamp(f["test_end"], tz="UTC"))
            for f in json.loads((FOLDS / zo.BOOKS["nnp"][2]).read_text())["folds"]}
    rows = []
    for fid, (a, b) in wins.items():
        for p in (SINK / f"NNP_ZL_{tag}_{fid}").glob("*.feather"):
            d = pd.read_feather(p)
            d["date"] = pd.to_datetime(d["date"], utc=True)
            d = d[(d["date"] >= a) & (d["date"] < b)]
            rows.append(d.assign(pair=p.stem.split("__")[0].replace("_", "/"), fold=fid)[["pair", "date", "fold", "r", "bit"]])
    return pd.concat(rows, ignore_index=True).drop_duplicates(["pair", "date"])


def ba(t: np.ndarray, p: np.ndarray) -> float:
    return 0.5 * ((t & p).sum() / max(t.sum(), 1) + (~t & ~p).sum() / max((~t).sum(), 1))


def preds(rid: str) -> pd.DataFrame:
    t = pd.concat([pd.read_parquet(p) for p in sorted(PREDS.glob(f"{rid}_f*.parquet"))], ignore_index=True)
    t["date"] = pd.to_datetime(t["date"], utc=True)
    t = t.sort_values(["pair", "date"])
    t["zdir"] = t["predict_gain"] - t.groupby("pair")["predict_gain"].transform(
        lambda s: s.rolling(200, min_periods=16).mean())
    return t


def score() -> int:
    ref = json.loads((zo.RESULTS / "achievable.json").read_text())["nnp"]["cells"]
    doc = {}
    P = {rid: preds(rid) for rid in ARMS}
    for tag in CELLS:
        s = sinks(tag)
        s["era"] = s["fold"].map(lambda f: "early" if f in zo.EARLY else "late")
        s = s[s["fold"] != "f00"]
        for rid, p in P.items():
            d = s.merge(p, on=["pair", "date"], how="left")
            for era in ("early", "late"):
                e = d[(d["era"] == era) & d["predict_gain"].notna()]
                t = e["bit"].astype(bool).to_numpy()
                fired = e["enter_long"] == 1
                doc.setdefault(tag, {}).setdefault(era, {})[rid] = {
                    "n": int(len(e)), "coverage": round(len(e) / max(int((d["era"] == era).sum()), 1), 4),
                    "BA_sign": round(ba(t, (e["predict_gain"] > 0).to_numpy()), 4),
                    "BA_z": round(ba(t[e["zdir"].notna().to_numpy()],
                                     (e["zdir"].dropna() > 0).to_numpy()), 4),
                    "rho": round(float(e["predict_gain"].rank().corr(e["r"].rank())), 4),
                    "pred_pos_share": round(float((e["predict_gain"] > 0).mean()), 4),
                    "n_fired": int(fired.sum()),
                    "fired_lift": round(float(t[fired.to_numpy()].mean() - t.mean()), 4) if fired.any() else None}
            for era in ("early", "late"):
                doc[tag][era]["ref_055"] = {"base_rate": ref[tag][era]["base_rate"],
                                            "persistence": ref[tag][era]["persistence"]["A"],
                                            "logistic": ref[tag][era]["logistic"]["A"]}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    for tag, v in doc.items():
        for era, w in v.items():
            r = w["ref_055"]
            print(f"{tag} {era}: base {r['base_rate']:.3f} persist {r['persistence']:.3f} logit {r['logistic']:.3f}")
            for rid in ARMS:
                x = w[rid]
                print(f"   {rid:12s} n{x['n']:6d} BA_sign {x['BA_sign']:.3f} BA_z {x['BA_z']:.3f} rho {x['rho']:+.3f} "
                      f"pos {x['pred_pos_share']:.2f} fired {x['n_fired']:5d} lift {x['fired_lift']}")
    return 0


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"tables": tables, "score": score}.get(stage, lambda: (print(__doc__), 2)[1])())
